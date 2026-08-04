import os
import json
import csv
import hashlib
import numpy as np

from ouster.sdk import core
from ouster.sdk import bag as ouster_bag


def parse_ouster_raw_bag_to_xyzirt(
        bag_file_path,
        index_output_folder,
        point_output_folder,
        metadata_output_folder,
        sensor_index=0,
        use_channel="REFLECTIVITY",
        save_ply=True,
        save_npy=True,
        min_range_mm=500):
    """
    Parse Ouster raw lidar_packets stored in a ROS bag into per-scan point clouds.

    Output point columns:
        x, y, z, intensity, ring, column_timestamp, frame_id, column_id

    Notes:
        - x/y/z are in the LiDAR sensor frame unless the Ouster driver metadata
          contains an extrinsic transform.
        - intensity is selected from REFLECTIVITY, SIGNAL, NEAR_IR, or RANGE.
        - timestamp is column-level timestamp from Ouster LidarScan.
        - ring is row index in the organized scan.
    """

    if not os.path.isfile(bag_file_path):
        raise FileNotFoundError(f"Bag file does not exist: {bag_file_path}")
    
    os.makedirs(index_output_folder, exist_ok=True)
    os.makedirs(point_output_folder, exist_ok=True)
    os.makedirs(metadata_output_folder, exist_ok=True)


    metadata_output_path = os.path.join(metadata_output_folder, "ouster_metadata.json")


    try:
        # First try to read metadata from current bag
        scan_source = ouster_bag.BagScanSource(bag_file_path)
        metadata_list = scan_source.sensor_info

        if len(metadata_list) == 0:
            raise ValueError("No Ouster metadata found in bag")
        
        if sensor_index >= len(metadata_list):
            raise IndexError(
                f"sensor_index={sensor_index} out of range. "
                f"Only {len(metadata_list)} sensor(s) found."
            )

        metadata = metadata_list[sensor_index]
        print ("Using metadata from bag")

        # Save metadata JSON for reproducibility.
        with open(metadata_output_path, "w") as f:
            f.write(metadata.to_json_string())
    
    except Exception as e:
        print(f"Failed to read metadata from current bag: {e}")
        
        if not os.path.exists(metadata_output_path):
            raise FileNotFoundError(
                f"No metadata in current bag and external metadata file does not exist: "
                f"{metadata_output_path}"
            )
        print(f"Loading metadata from saved file: {metadata_output_path}")

        scan_source = ouster_bag.BagScanSource(bag_file_path, meta = [metadata_output_path])
        metadata_list = scan_source.sensor_info

        if len(metadata_list) == 0:
            raise ValueError("Failed to load metadata from external file")

        if sensor_index >= len(metadata_list):
            raise IndexError(
                f"sensor_index={sensor_index} out of range after loading metadata. "
                f"Only {len(metadata_list)} sensor(s) found."
            )

        metadata = metadata_list[sensor_index]


    xyz_lut = core.XYZLut(metadata)

    # range_mm = scan.field(core.ChanField.RANGE)
    # reflectivity = scan.field(core.ChanField.REFLECTIVITY)
    # timestamp = scan.timestamp

    channel_map = {
        "REFLECTIVITY": core.ChanField.REFLECTIVITY,
        "SIGNAL": core.ChanField.SIGNAL,
        "NEAR_IR": core.ChanField.NEAR_IR,
        "RANGE": core.ChanField.RANGE,
    }

    if use_channel not in channel_map:
        raise ValueError(
            f"use_channel must be one of {list(channel_map.keys())}, got {use_channel}"
        )

    selected_channel = channel_map[use_channel]


    index_txt_path = os.path.join(index_output_folder, "_slash_ousterO1_slash_lidar_packets.txt")

    with open(index_txt_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "lidar_index",
            "frame_id",
            "first_valid_column_timestamp",
            "last_valid_column_timestamp",
            "num_valid_points",
            "LiDAR_hash"
        ])

        for scan_index, scan_set in enumerate(scan_source):
            
            scan = scan_set[sensor_index]

            if scan is None:
                continue

            # Organized range image: H x W
            range_mm = scan.field(core.ChanField.RANGE)

            # XYZ: H x W x 3
            xyz = xyz_lut(scan)
            # intensity: H x W
            intensity = scan.field(selected_channel)
            # raw signal: H x W
            raw_signal = scan.field(core.ChanField.SIGNAL)

            H, W = range_mm.shape

            # ring: H x W
            ring = np.repeat(np.arange(H, dtype=np.int32)[:, None], W, axis=1)

            # column id: H x W
            column_id = np.repeat(np.arange(W, dtype=np.int32)[None, :], H, axis=0)

            # column timestamp: W
            column_timestamp = scan.timestamp.astype(np.int64)

            # expand to H x W
            timestamp_img = np.repeat(column_timestamp[None, :], H, axis=0)

            frame_id_img = np.full((H, W), scan.frame_id, dtype=np.int64)

            valid = range_mm > min_range_mm
            valid = valid & np.isfinite(xyz[:, :, 0])
            valid = valid & np.isfinite(xyz[:, :, 1])
            valid = valid & np.isfinite(xyz[:, :, 2])
            valid = valid & (timestamp_img > 0)

            if not np.any(valid):
                continue

            # Output columns:
            # x, y, z, intensity, timestamp, raw_signal, ring, frame_id, column_id
            points = np.column_stack((
                xyz[:, :, 0][valid],
                xyz[:, :, 1][valid],
                xyz[:, :, 2][valid],
                intensity[valid].astype(np.float64),
                timestamp_img[valid].astype(np.int64),
                raw_signal[valid].astype(np.float64),
                ring[valid].astype(np.int32),
                frame_id_img[valid].astype(np.int64),
                column_id[valid].astype(np.int32),
            ))

            points_contiguous = np.ascontiguousarray(points)
            md5_scan = hashlib.md5(points_contiguous.tobytes()).hexdigest()

            hash_branch = os.path.join(point_output_folder, md5_scan[0:2], md5_scan[2:4])
            os.makedirs(hash_branch, exist_ok=True)

            npy_file = ""
            ply_file = ""

            if save_npy:
                npy_file = os.path.join(hash_branch, f"{md5_scan}.npy")
                np.save(npy_file, points)

            if save_ply:
                ply_file = os.path.join(hash_branch, f"{md5_scan}.ply")
                write_ouster_points_to_ascii_ply(ply_file, points)

            valid_timestamps = timestamp_img[valid]
            first_valid_ts = int(np.min(valid_timestamps))
            last_valid_ts = int(np.max(valid_timestamps))

            writer.writerow([
                scan_index,
                int(scan.frame_id),
                first_valid_ts,
                last_valid_ts,
                int(points.shape[0]),
                md5_scan
            ])

            if scan_index % 100 == 0:
                print(f"Parsed Ouster scan {scan_index}, points = {points.shape[0]}")

    print(f"Finished parsing Ouster bag: {bag_file_path}")
    print(f"Index file: {index_txt_path}")
    print(f"Metadata file: {metadata_output_path}")


def write_ouster_points_to_ascii_ply(ply_file, points):
    """
    Write Ouster points to ASCII PLY.

    points columns:
        x, y, z, intensity, timestamp, raw_signal, ring, frame_id, column_id
    """

    if points.ndim != 2 or points.shape[1] != 9:
        raise ValueError("points must have shape (N, 9)")

    with open(ply_file, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property float intensity\n")
        f.write("property double timestamp\n")
        f.write("property float raw_signal\n")
        f.write("property int ring\n")
        f.write("property int frame_id\n")
        f.write("property int column_id\n")
        f.write("end_header\n")

        np.savetxt(
            f,
            points,
            # fmt="%.8f %.8f %.8f %.4f %d %d %d %d"
            fmt="%.8f %.8f %.8f %.4f %.0f %.4f %d %d %d"
        )