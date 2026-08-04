"""
Main runner for GNSS/IMU EKF localization.
"""

from asyncio.log import logger

import pandas as pd
import numpy as np
from src.odometry.lidar_odometry import KissICPSolver
from src.utils.config_loader import load_config
from src.utils.data_loader import SLAMDataLoader
from src.utils.logger import get_logger
from kiss_icp.kiss_icp import KissICP
from kiss_icp.config import KISSConfig
from kiss_icp.config.config import MappingConfig
from src.preprocessing.coord_transform import SLAMCoordTransform
import time
import matplotlib.pyplot as plt
from src.preprocessing import time_sync
import folium
import contextily as ctx
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import LineString
from src.preprocessing.kalman_filter import EKF





if __name__ == "__main__":
    # from scipy.spatial.transform import Rotation

    # euler_deg = [0.77, 5.35, 0.08]  # roll, pitch, yaw
    # R = Rotation.from_euler('xyz', euler_deg, degrees=True).as_matrix()
    # print(R)
    cfg = load_config("config/default.yaml")
    data_loader = SLAMDataLoader(cfg)
    coord_transform = SLAMCoordTransform(cfg)

    gps_dict = data_loader.load_all_gps("mapping_van_2026")
    common_start_time, common_end_time = time_sync.get_common_time_range(gps_dict, lock_status=0)
    reference_timestamp_ns = time_sync.generate_reference_timestamps(common_start_time, common_end_time)

    aligned_gps_dict = time_sync.align_gps(gps_dict, reference_timestamp_ns, coord_transform, min_lock_status=0)

    # calculate relative position of the 3 GPS antennas to verify extrinsic calibration
    # and also to check GPS data quality (e.g. if the relative position is stable and close to the expected values)

    relative_front_rear = np.linalg.norm(aligned_gps_dict["GPS_SparkFun_Front_GGA"]["ENU"] - aligned_gps_dict["GPS_SparkFun_RearRight_GGA"]["ENU"], axis=1)
    relative_left_rear = np.linalg.norm(aligned_gps_dict["GPS_SparkFun_RearLeft_GGA"]["ENU"] - aligned_gps_dict["GPS_SparkFun_RearRight_GGA"]["ENU"], axis=1)

    #  load IMU data
    imu_data = data_loader.load_all_imu("mapping_van_2026")
    imu_timestamps_ns = imu_data["timestamp_ns"].values
    N_fixed = aligned_gps_dict["n_fixed"]

    gps_timestamps_ns = aligned_gps_dict["timestamps_ns"]
    T_vehicle_poses = coord_transform.estimate_vehicle_pose(aligned_gps_dict)
    vehicle_poses = coord_transform.T_to_pose(T_vehicle_poses)
    vehicle_velocities = coord_transform.estimate_vehicle_velocity(vehicle_poses, gps_timestamps_ns)

    ekf = EKF(cfg)
    gps_idx = 0

    # RTK Full Fix (3/3 receivers fixed)
    # position: 2cm horizontal, 5cm vertical
    # orientation: ~0.1 deg = 0.0017 rad
    # R_full_fix = np.diag([
    #     0.02**2, 0.02**2, 0.05**2,          # position (m²)
    #     0.000003, 0.000003, 0.000003     # orientation (rad²)
    # ])
    R_full_fix = np.diag([0.2**2, 0.2**2, 0.5**2,
    np.deg2rad(3.0)**2,
    np.deg2rad(3.0)**2,
    np.deg2rad(5.0)**2])

    # Partial Fix (1-2 receivers fixed)
    # degrade by 10x
    R_partial_fix = np.diag([
        0.2**2, 0.2**2, 0.5**2,
            np.deg2rad(30.0)**2,
            np.deg2rad(30.0)**2,
            np.deg2rad(45.0)**2])

    trajectory_positions  = []
    trajectory_velocities = []
    trajectory_eulers     = []
    trajectory_timestamps = []
    ekf_yaws   = []
    gps_yaws   = []
    gps_yaws_unwrap = []
    yaw_timestamps = []
    accel_all = imu_data[['accel_x', 'accel_y', 'accel_z']].values.astype(float)  # (N, 3)
    gyro_all  = imu_data[['gyro_x',  'gyro_y',  'gyro_z' ]].values.astype(float)  # (N, 3)
   
    for i in range(1, len(imu_data)):
        
        ts = imu_timestamps_ns[i]
        dt = (imu_timestamps_ns[i] - imu_timestamps_ns[i-1]) / 1e9
        if dt <= 0 or dt > 0.2:
            continue

        accel = accel_all[i]
        gyro  = gyro_all[i]

        while gps_idx < len(gps_timestamps_ns) and gps_timestamps_ns[gps_idx] < ts - 20_000_000:
            gps_idx += 1

        if not ekf.initialized:
            if gps_idx < len(gps_timestamps_ns):
                gps_ts = gps_timestamps_ns[gps_idx]
                if abs(ts - gps_ts) < 20_000_000:
                    n_fixed = aligned_gps_dict["n_fixed"][gps_idx]
                    if n_fixed == 3:
                        p_init     = vehicle_poses[gps_idx, :3]
                        euler_init = vehicle_poses[gps_idx, 3:]
                        v_init     = vehicle_velocities[gps_idx]
                        ekf.initialize(p_init, v_init, euler_init)
                        gps_idx += 1
            continue

        # predict
        ekf.predict(accel, gyro, dt)

        # update if GPS close enough
        if gps_idx < len(gps_timestamps_ns):
            gps_ts = gps_timestamps_ns[gps_idx]
            if abs(ts - gps_ts) < 20_000_000:
                n_fixed = aligned_gps_dict["n_fixed"][gps_idx]
                z = vehicle_poses[gps_idx]


                # if n_fixed == 3:
                # ekf.update(z, R_full_fix)
                # elif n_fixed == 2:
                ekf.update_position_only(z[:3], R_partial_fix[:3, :3])
                # else:
                    # skip update if GPS quality too bad
                    # pass
                # record yaw at GPS update moments
                ekf_yaws.append(np.degrees(ekf.state[8]))
                gps_yaws.append(np.degrees(z[5]))
                yaw_timestamps.append(ts)

                gps_idx += 1

        trajectory_positions.append(ekf.position.copy())
        trajectory_velocities.append(ekf.velocity.copy())
        trajectory_eulers.append(ekf.euler.copy())
        trajectory_timestamps.append(ts)

        if i % 5000 == 0:
            logger.info(f"EKF progress: {i}/{len(imu_data)}, gps_idx={gps_idx}/{len(gps_timestamps_ns)}")

    # plot yaw comparison
    ekf_yaws        = np.array(ekf_yaws)
    gps_yaws        = np.array(gps_yaws)
    yaw_timestamps  = np.array(yaw_timestamps)
    


    plt.figure(figsize=(10, 6))
    plt.plot(gps_timestamps_ns, relative_front_rear, label='Front-Rear',
             color='blue')
    plt.plot(gps_timestamps_ns, relative_left_rear, label='Left-Rear',
             color='green')

    plt.xlabel("Timestamp (ns)")
    plt.ylabel("Relative Distance (m)")
    plt.title("GPS Antenna Relative Positions")
    plt.legend()
    plt.grid(True, alpha=0.3)
    # plt.show()
    ekf_yaws_unwrapped = np.degrees(np.unwrap(np.radians(ekf_yaws)))
    gps_yaws_unwrapped = np.degrees(np.unwrap(np.radians(gps_yaws)))
    yaw_residuals   = ekf_yaws_unwrapped - gps_yaws_unwrapped
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(yaw_timestamps, ekf_yaws_unwrapped, label='EKF yaw', color='blue')
    axes[0].plot(yaw_timestamps, gps_yaws_unwrapped, label='GPS yaw (unwrap)', color='orange', alpha=0.7)
    axes[0].set_ylabel("Yaw (deg)")
    axes[0].set_title("EKF vs GPS Yaw")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(yaw_timestamps, yaw_residuals, label='Yaw residual (unwrap)', color='orange', alpha=0.7)
    axes[1].axhline(0, color='black', linewidth=0.5)
    axes[1].set_ylabel("Residual (deg)")
    axes[1].set_xlabel("Timestamp (ns)")
    axes[1].set_title("Yaw Residual (GPS - EKF)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    vehicle_pose_lla = coord_transform.enu_to_lla(vehicle_poses[:, :3])
    refined_trajectory_lla = coord_transform.enu_to_lla(np.array(trajectory_positions))

    rear_left_lla = coord_transform.enu_to_lla(aligned_gps_dict["GPS_SparkFun_RearLeft_GGA"]["ENU"])
    rear_right_lla = coord_transform.enu_to_lla(aligned_gps_dict["GPS_SparkFun_RearRight_GGA"]["ENU"])
    front_lla = coord_transform.enu_to_lla(aligned_gps_dict["GPS_SparkFun_Front_GGA"]["ENU"])

    gdf_rear_left = gpd.GeoDataFrame(
        geometry=[LineString(zip(rear_left_lla[:, 1], rear_left_lla[:, 0]))],
        crs="EPSG:4326").to_crs(epsg=3857)
    gdf_rear_right = gpd.GeoDataFrame(
        geometry=[LineString(zip(rear_right_lla[:, 1], rear_right_lla[:, 0]))],
        crs="EPSG:4326").to_crs(epsg=3857)
    gdf_front = gpd.GeoDataFrame(
        geometry=[LineString(zip(front_lla[:, 1], front_lla[:, 0]))],
        crs="EPSG:4326").to_crs(epsg=3857)

# vehicle pose from GPS only
    gdf_gps = gpd.GeoDataFrame(
        geometry=[LineString(zip(vehicle_pose_lla[:, 1], vehicle_pose_lla[:, 0]))],
        crs="EPSG:4326").to_crs(epsg=3857)

# vehicle pose from ELF
    gdf_ekf = gpd.GeoDataFrame(
        geometry=[LineString(zip(refined_trajectory_lla[:, 1], refined_trajectory_lla[:, 0]))],
        crs="EPSG:4326").to_crs(epsg=3857)

    fig, ax = plt.subplots(figsize=(12, 8))
    gdf_rear_left.plot(ax=ax, color='red', linewidth=2, label='Rear Left')
    gdf_rear_right.plot(ax=ax, color='green', linewidth=2, label='Rear Right')
    gdf_front.plot(ax=ax, color='blue', linewidth=2, label='Front')
    gdf_gps.plot(ax=ax, color='purple',  linewidth=2, label='GPS only')
    gdf_ekf.plot(ax=ax, color='orange', linewidth=2, label='EKF')
    ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery)
    ax.legend()
    plt.title("GPS vs EKF Trajectory")
    # plt.show()

    plt.tight_layout()
    plt.show()

    # #