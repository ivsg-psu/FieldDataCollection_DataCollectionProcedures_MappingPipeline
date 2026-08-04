"""
project_point_cloud.py
----------------------
Project LiDAR point clouds from sensor frame to ENU frame.

Pipeline:
    point_sensor (N, 9)
        ↓ T_sensor_to_vehicle
    point_vehicle
        ↓ T_vehicle_to_ENU(t)
    point_ENU
        ↓ accumulate all frames
    HD Map point cloud
"""

import numpy as np
import pandas as pd
from pathlib import Path
from src.utils.logger import get_logger
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from src.preprocessing.coord_transform import SLAMCoordTransform
import src.preprocessing.time_sync as time_sync
from src.odometry.lidar_odometry import KissICPSolver
from src.utils.data_loader import SLAMDataLoader
from src.utils.config_loader import load_config
import matplotlib.pyplot as plt


logger = get_logger(__name__)




def project_single_scan(points_sensor: np.ndarray,
                         T_sensor_to_vehicle: np.ndarray,
                         T_vehicle_to_ENU: np.ndarray) -> np.ndarray:
    """
    Project a single LiDAR scan from sensor frame to ENU frame.

    Parameters
    ----------
    points_sensor      : (N, 9) point cloud in sensor frame
    T_sensor_to_vehicle : (4, 4) extrinsic calibration
    T_vehicle_to_ENU   : (4, 4) vehicle pose in ENU at this timestamp

    Returns
    -------
    points_ENU : (N, 3) projected XYZ in ENU frame
    """
    assert T_sensor_to_vehicle.shape == (4, 4), "T_sensor_to_vehicle must be 4x4"
    assert T_vehicle_to_ENU.shape == (4, 4), "T_vehicle_to_ENU must be 4x4"
    assert points_sensor.shape[1] >= 3, 'points_sensor must have shape (N, 3)'
    points_ENU = T_vehicle_to_ENU @ T_sensor_to_vehicle @ points_sensor

    return points_ENU


def project_all_scans(lidar_index: pd.DataFrame,
                       time_col: str,
                       vehicle_poses: np.ndarray,
                       vehicle_timestamps_ns: np.ndarray,
                       T_sensor_to_vehicle: np.ndarray,
                       data_loader,
                       lidar_type: str = "ouster",
                       voxel_size: float = None) -> np.ndarray:
    """
    Project all LiDAR scans to ENU frame and accumulate.

    Parameters
    ----------
    lidar_index          : LiDAR index DataFrame
    time_col             : timestamp column name
    vehicle_poses        : (M, 4, 4) vehicle poses in ENU
    vehicle_timestamps_ns: (M,) timestamps for vehicle poses
    T_sensor_to_vehicle  : (4, 4) extrinsic calibration
    data_loader          : SLAMDataLoader instance
    lidar_type           : "ouster" or "velodyne"
    voxel_size           : if set, downsample output map

    Returns
    -------
    map_points : (K, 3) accumulated point cloud in ENU
    """
    pass


def voxel_downsample(points: np.ndarray,
                     voxel_size: float) -> np.ndarray:
    """
    Downsample point cloud using voxel grid.

    Parameters
    ----------
    points     : (N, 3) point cloud
    voxel_size : voxel size in metres

    Returns
    -------
    downsampled : (M, 3) downsampled point cloud
    """
    pass


def save_point_cloud(points: np.ndarray,
                     output_path: str,
                     format: str = "npy") -> None:
    """
    Save point cloud to file.

    Parameters
    ----------
    points      : (N, 3) or (N, 4+) point cloud
    output_path : output file path
    format      : "npy", "ply", or "pcd"
    """
    pass

def save_to_ply(points: np.ndarray, output_path: str):
    """
    Save point cloud to ASCII PLY file.
    points: (N, 4) [x, y, z, intensity]
    """
    N = len(points)
    with open(output_path, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property float intensity\n")
        f.write("end_header\n")
        np.savetxt(f, points, fmt="%.6f %.6f %.6f %.4f")
    logger.info(f"Saved {N} points to {output_path}")

def save_trajectory_to_ply(vehicle_poses: np.ndarray, output_path: str):
    """
    Save vehicle trajectory to PLY file with intensity=255.
    vehicle_poses: (N, 4, 4)
    """
    positions = vehicle_poses[:, :3, 3]  # (N, 3)
    intensity = np.full((len(positions), 1), 255.0)
    points = np.hstack([positions, intensity])  # (N, 4)
    
    N = len(points)
    with open(output_path, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property float intensity\n")
        f.write("end_header\n")
        np.savetxt(f, points, fmt="%.6f %.6f %.6f %.4f")
    logger.info(f"Saved trajectory {N} points to {output_path}")


if __name__ == "__main__":


    cfg = load_config("config/default.yaml")
    data_loader = SLAMDataLoader(cfg)
    coord_transform = SLAMCoordTransform(cfg)
    main_bags_prefix = "mapping_van_2026"
    gps_dict = data_loader.load_all_gps(main_bags_prefix)
    main_bags = data_loader.discover_bags("mapping_van_2026")
    
    # load T_sensor_to_vehicle from config
    T_velodyne_to_vehicle = np.array(cfg["calibration"]["velodyne_lidar"]["T"])
    T_ouster_to_vehicle = np.array(cfg["calibration"]["ouster_lidar"]["T"])
   
    # Load LiDAR index
    velodyne_index, time_col = data_loader.load_all_lidar_index(main_bags_prefix, "velodyne")
    velodyne_timestamp_ns = velodyne_index["Device Time (nanoseconds)"]

    ouster_bags = data_loader.discover_bags("mapping_van_OusterO1")
    if not ouster_bags:
        logger.error("No bag folders found. Exiting.")

    ouster_bag_idx = 7
    ouster_packet_suffix = "lidar_packets.txt"
    ouster_index_info = data_loader.load_lidar_index(ouster_bags[ouster_bag_idx].name, ouster_packet_suffix)
    ouster_timestamp_ns = ouster_index_info['first_valid_column_timestamp']
    
    # use ouster timestamp to find start and end time for corresponding velodyne index
    start_timestamp_ns = ouster_timestamp_ns.iloc[0]
    end_timestamp_ns = ouster_timestamp_ns.iloc[-1]

    start_idx = np.searchsorted(velodyne_timestamp_ns, start_timestamp_ns, side = 'left')
    end_idx = np.searchsorted(velodyne_timestamp_ns, end_timestamp_ns, side = 'right')

    logger.info(f"ouster start: {start_timestamp_ns}")
    logger.info(f"ouster end:   {end_timestamp_ns}")
    logger.info(f"velodyne full range: {velodyne_index['Device Time (nanoseconds)'].iloc[0]} -> {velodyne_index['Device Time (nanoseconds)'].iloc[-1]}")
    logger.info(f"velodyne_index_load range: {velodyne_timestamp_ns.iloc[0]} -> {velodyne_timestamp_ns.iloc[-1]}")

    velodyne_index_load = velodyne_index[start_idx:end_idx + 1].reset_index(drop=True)
    velodyne_timestamp_ns = velodyne_timestamp_ns[start_idx:end_idx + 1].reset_index(drop=True)

    logger.info(f"ouster start: {start_timestamp_ns}")
    logger.info(f"ouster end:   {end_timestamp_ns}")
    logger.info(f"velodyne full range: {velodyne_index['Device Time (nanoseconds)'].iloc[0]} -> {velodyne_index['Device Time (nanoseconds)'].iloc[-1]}")
    logger.info(f"velodyne_index_load range: {velodyne_timestamp_ns.iloc[0]} -> {velodyne_timestamp_ns.iloc[-1]}")
    
    N_velodyne_scans = len(velodyne_index_load)
    N_ouster_scans = len(ouster_timestamp_ns)

    
    all_velodyne_points = []
    hash_velodyne_root = Path(cfg["paths"]["hash_velodyne_root"])

    velodyne_aligned_gps_dict = time_sync.align_gps(gps_dict, velodyne_timestamp_ns,coord_transform)
    ouster_aligned_gps_dict = time_sync.align_gps(gps_dict, ouster_timestamp_ns,coord_transform)
   
    velodyne_timestamp_ns_valid = velodyne_aligned_gps_dict["timestamps_ns"].values
    vehicle_poses_velodyne_ref = coord_transform.estimate_vehicle_pose(velodyne_aligned_gps_dict)

    N_test_default = 100
    N_test = min(N_test_default, len(velodyne_index_load))
    all_points_velodyne = []
    loop_start = np.searchsorted(velodyne_timestamp_ns.values, velodyne_timestamp_ns_valid[0])
    for k in range(loop_start, loop_start + N_test, 2):
        velodyne_hash_tag = velodyne_index_load["LiDAR Hashtag"].iloc[k]
        first_timestamp_ns = velodyne_timestamp_ns.iloc[k]
        # print (first_timestamp_ns)
        points_velodyne = data_loader.load_scan(velodyne_hash_tag, hash_root = hash_velodyne_root)
        # Filter points within 30m radius
        # xyz = np.column_stack([
        #     points_velodyne['x'].astype(np.float64),
        #     points_velodyne['y'].astype(np.float64),
        #     points_velodyne['z'].astype(np.float64)
        # ])
        # radius = np.linalg.norm(xyz, axis=1)
        # mask = (radius < 20) & (points_velodyne['z'].astype(np.float64) <= 3)
        # points_velodyne = points_velodyne[mask]
        N = len(points_velodyne)
        scan_timestamp_ns = time_sync.compute_point_time_ns(first_timestamp_ns, points_velodyne)
        vehicle_poses_velodyne_interp = time_sync.interpolate_tform_to_lidarpoints(scan_timestamp_ns, velodyne_timestamp_ns_valid, vehicle_poses_velodyne_ref)
 
        points_velodyne_xyz = np.column_stack([
                                points_velodyne['x'].astype(np.float64),
                                points_velodyne['y'].astype(np.float64),
                                points_velodyne['z'].astype(np.float64)
                            ])
        intensity = points_velodyne['intensity'].astype(np.float64)
        # Homogeneous coordinates (N, 4)
        pts_h = np.hstack([points_velodyne_xyz, np.ones((N, 1))])
        
        # T_sensor_to_ENU = T_vehicle_to_ENU @ T_sensor_to_vehicle
        # vehicle_poses_interp: (N, 4, 4)
        T_to_enu = vehicle_poses_velodyne_interp @ T_velodyne_to_vehicle  # (N, 4, 4)
        # T_to_enu = vehicle_poses_velodyne_ref[k] @ T_velodyne_to_vehicle  # (N, 4, 4)
        # Per-point projection (N, 4)
        points_enu_h_velodyne = np.einsum('nij,nj->ni', T_to_enu, pts_h)
        # logger.info(f"T_to_enu shape: {T_to_enu.shape}")
        # logger.info(f"pts_h shape: {pts_h.shape}")
        # logger.info(f"vehicle_poses_velodyne_interp shape: {vehicle_poses_velodyne_interp.shape}")
        # points_enu_h_velodyne = (T_to_enu @ pts_h.T).T
        # Combine xyz_enu + intensity
        points_out_velodyne = np.column_stack([points_enu_h_velodyne[:, :3], intensity])
        all_points_velodyne.append(points_out_velodyne)

    map_points = np.vstack(all_points_velodyne)  # (N_total, 4)
    logger.info(f"Total points: {len(map_points)}")


    # Ouster
    ouster_timestamp_ns_valid = ouster_aligned_gps_dict["timestamps_ns"].values
    vehicle_poses_ouster_ref = coord_transform.estimate_vehicle_pose(ouster_aligned_gps_dict)

    hash_ouster_root = Path(cfg["paths"]["hash_ouster_root"])
    ouster_loop_start = np.searchsorted(ouster_timestamp_ns.values, ouster_timestamp_ns_valid[0])

    all_points_ouster = []
    N_test = min(N_test_default, len(ouster_index_info))
   
    for k in range(ouster_loop_start, ouster_loop_start + N_test, 5):
        ouster_hash_tag = ouster_index_info["LiDAR_hash"].iloc[k]
        first_timestamp_ns = ouster_timestamp_ns.iloc[k]
        # print (first_timestamp_ns)
        points_ouster = data_loader.load_scan(ouster_hash_tag, hash_root=hash_ouster_root)
        
        N = len(points_ouster)
        scan_timestamp_ns = points_ouster[:, 4].astype(np.float64)  # Ouster: column 4 is absolute timestamp ns
        
        vehicle_poses_ouster_interp = time_sync.interpolate_tform_to_lidarpoints(
            scan_timestamp_ns, ouster_timestamp_ns_valid, vehicle_poses_ouster_ref)
        
        points_ouster_xyz = points_ouster[:, :3]
        intensity = points_ouster[:, 5]
        
        pts_h = np.hstack([points_ouster_xyz, np.ones((N, 1))])
        
        T_to_enu = vehicle_poses_ouster_interp @ T_ouster_to_vehicle  # (N, 4, 4)
        points_enu_h_ouster = np.einsum('nij,nj->ni', T_to_enu, pts_h)
        
        points_out_ouster = np.column_stack([points_enu_h_ouster[:, :3], intensity])
        all_points_ouster.append(points_out_ouster)

    map_points_ouster = np.vstack(all_points_ouster)
    logger.info(f"Ouster total points: {len(map_points_ouster)}")

    p_vehicle = vehicle_poses_velodyne_ref[:, :3, 3]
    z_vehicle = np.mean(p_vehicle[:, 2])
    # print (z_vehicle)

    save_to_ply(map_points, "./results/velodyne_map.ply")
    save_to_ply(map_points_ouster, "./results/ouster_map_dense.ply")


    # save_trajectory_to_ply(vehicle_poses_velodyne_ref[:N_test], "./results/trajectory_vehicle.ply")

    # pts_velodyne_filtered = map_points[map_points[:, 2] < z_vehicle]
    # step = 50
    # pts_plot = pts_velodyne_filtered[::step]

    # fig = plt.figure(figsize=(12, 8))
    # ax = fig.add_subplot(111, projection='3d')

    # sc = ax.scatter(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2],
    #                 c='r',  # intensity
    #                 s= 1, cmap='viridis')
    
    # # Ouster
    # pts_ouster_filtered = map_points_ouster[map_points_ouster[:, 2] < z_vehicle]
    # # pts_plot_o = map_points_ouster[::step]
    # pts_plot_o = pts_ouster_filtered[::step]
    # ax.scatter(pts_plot_o[:, 0], pts_plot_o[:, 1], pts_plot_o[:, 2],
    #        c='b', s= 1, alpha=0.5, label='Ouster')
    
    # # Vehicle poses
    # p_vehicle = vehicle_poses_velodyne_ref[:, :3, 3]

    # ax.plot(p_vehicle[:N_test, 0], p_vehicle[:N_test, 1], p_vehicle[:N_test, 2], 
    #         'r-', linewidth=1.5, label='Vehicle trajectory')
    # ax.scatter(p_vehicle[0, 0], p_vehicle[0, 1], p_vehicle[0, 2],
    #         c='green', s=100, marker='o', label='Start')
    # ax.scatter(p_vehicle[N_test-1, 0], p_vehicle[N_test-1, 1], p_vehicle[N_test-1, 2],
    #         c='red', s=100, marker='x', label='End')

    # plt.colorbar(sc, label='Intensity')
    # ax.set_xlabel("East (m)")
    # ax.set_ylabel("North (m)")
    # ax.set_zlabel("Up (m)")
    # ax.set_title("Velodyne Point Cloud Map (ENU)")
    # plt.show()





    # Project all scans
    # TODO: call project_all_scans

    # Save result
    # TODO: save map points