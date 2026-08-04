import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from src.preprocessing.coord_transform import SLAMCoordTransform
import src.preprocessing.time_sync as time_sync
from src.odometry.lidar_odometry import KissICPSolver
from src.utils.data_loader import SLAMDataLoader
from src.utils.config_loader import load_config
from src.utils.logger import get_logger
import matplotlib.pyplot as plt

logger = get_logger(__name__)

def trim_gps_data_by_time(gps_data: pd.DataFrame, start_time_ns: int, end_time_ns: int, min_lock_status = 6) -> pd.DataFrame:
    gps_timestamps_ns = time_sync.compute_gps_timestamp_to_ns(gps_data)
    mask = (gps_timestamps_ns >= start_time_ns) & \
            (gps_timestamps_ns <= end_time_ns) & \
            (gps_data['LockStatus'].values >= min_lock_status)
    trimmed_gps_data = gps_data[mask].reset_index(drop=True)
    trimmed_gps_data['timestamp_ns'] = gps_timestamps_ns[mask].copy()
    return trimmed_gps_data

def align_trajectories(gps_dict: dict, 
                       LiDAR_poses: np.ndarray, 
                       LiDAR_timestamps_ns: np.ndarray,
                       coord_transform) -> dict:
    start_time_ns = LiDAR_timestamps_ns[0]
    end_time_ns = LiDAR_timestamps_ns[-1]
    aligned_traj_dict = {}
    for gps_name, gps_data in gps_dict.items():
        timmed_gps_data = trim_gps_data_by_time(gps_data, start_time_ns, end_time_ns)
        if len(timmed_gps_data) == 0:
            logger.error(f"{gps_name}: no valid GPS data after filtering, filling with NaN")
            aligned_traj_dict[gps_name] = np.full((len(LiDAR_timestamps_ns), 3), np.nan)
            continue
        gps_enu = coord_transform.gps_to_enu(timmed_gps_data['Latitude'].values, timmed_gps_data['Longitude'].values, timmed_gps_data['Altitude'].values, alt_is_ellipsoidal=False)
        gps_enu_interp = time_sync.interpolate_to_timestamps(LiDAR_timestamps_ns, timmed_gps_data['timestamp_ns'].values, gps_enu)
        aligned_traj_dict[gps_name] = gps_enu_interp

    valid_mask = np.ones(len(LiDAR_timestamps_ns), dtype=bool)
    for gps_name in gps_dict.keys():
        valid_mask &= ~np.any(np.isnan(aligned_traj_dict[gps_name]), axis=1)
    
    logger.info(f"Valid frames: {np.sum(valid_mask)}/{len(LiDAR_timestamps_ns)}")

    for gps_name in gps_dict.keys():
        aligned_traj_dict[gps_name] = aligned_traj_dict[gps_name][valid_mask]
    aligned_traj_dict['timestamps_ns'] = LiDAR_timestamps_ns[valid_mask]
    aligned_traj_dict['LiDAR_poses'] = LiDAR_poses[valid_mask]
    return aligned_traj_dict


def rotation_to_axis_angle(R):
    r = Rotation.from_matrix(R)
    rotvec = r.as_rotvec()
    theta = np.linalg.norm(rotvec)
    if theta < 1e-10:
        return 0.0, np.array([0, 0, 1])
    return theta, rotvec / theta

def solve_hand_eye(A_list: np.ndarray, B_list: np.ndarray) -> np.ndarray:
    """Solve AX = XB for X using Tsai-Lenz method."""
    M = np.zeros((3, 3))
    for A, B in zip(A_list, B_list):
        R_a = A[:3, :3]
        R_b = B[:3, :3]
        theta_a, n_a = rotation_to_axis_angle(R_a)
        theta_b, n_b = rotation_to_axis_angle(R_b)
        a = 2 * np.sin(theta_a/2) * n_a
        b = 2 * np.sin(theta_b/2) * n_b
        M += np.outer(a, b)
    
    U, S, Vt = np.linalg.svd(M)
    R_x = U @ Vt
    if np.linalg.det(R_x) < 0:
        R_x = U @ np.diag([1, 1, -1]) @ Vt

    C = np.zeros((3 * len(A_list), 3))
    d = np.zeros(3 * len(A_list))
    for i, (A, B) in enumerate(zip(A_list, B_list)):
        R_a = A[:3, :3]
        t_a = A[:3, 3]
        t_b = B[:3, 3]
        C[3*i:3*i+3] = R_a - np.eye(3)
        d[3*i:3*i+3] = R_x @ t_b - t_a

    t_x, _, _, _ = np.linalg.lstsq(C, d, rcond=None)

    X = np.eye(4)
    X[:3, :3] = R_x
    X[:3, 3]  = t_x
    return X

def solve_hand_eye_iterative(A_list, B_list, 
                            t_init=np.array([1.7959, 0.0156, 2.1893]),
                            r_init=np.array([np.radians(0.77), np.radians(5.35), np.radians(0.08)])):
    
    def residual(params):
        rvec = params[:3]
        t    = params[3:]
        R_x  = Rotation.from_rotvec(rvec).as_matrix()
        total = 0.0
        for A, B in zip(A_list, B_list):
            X = np.eye(4)
            X[:3, :3] = R_x
            X[:3, 3]  = t
            diff = A @ X - X @ B
            total += np.sum(diff**2)
        return total
    
    params_init = np.concatenate([r_init, t_init])
    bounds = [
        (-np.deg2rad(10),  np.deg2rad(10)),   # roll
        (-np.deg2rad(10),  np.deg2rad(10)),   # pitch
        (-np.deg2rad(10),  np.deg2rad(10)),   # yaw
        (1.0, 3.0),                            # x
        (-0.2, 0.2),                           # y
        (1.7, 3.0),                            # z
    ]
    result = minimize(residual, params_init, 
                      method = 'L-BFGS-B',
                    #   bounds = bounds,
                      options = {'ftol': 1e-12, 'maxiter': 5000})
    
    R_x = Rotation.from_rotvec(result.x[:3]).as_matrix()
    t_x = result.x[3:]
    
    X = np.eye(4)
    X[:3, :3] = R_x
    X[:3, 3]  = t_x
    
    logger.info(f"Converged: {result.success}, fun: {result.fun:.6f}, normalized: {result.fun/len(A_list):.6f}")
    return X

def calibrate(gps_dict: dict, lidar_poses: np.ndarray, LiDAR_timestamps_ns: np.ndarray, coord_transform, step: int = 10) -> dict:
    aligned_traj_dict = align_trajectories(gps_dict, lidar_poses, LiDAR_timestamps_ns, coord_transform)
    vehicle_poses = coord_transform.estimate_vehicle_pose(aligned_traj_dict)
    lidar_poses_valid = aligned_traj_dict["LiDAR_poses"]
    if vehicle_poses.shape[0] != lidar_poses_valid.shape[0]:
        raise ValueError("lidar_poses and vehicle_poses must have the same size")
    
    N_poses = len(vehicle_poses)
    A = []
    B = []
    for i in range(step, N_poses):
        A_k = np.linalg.inv(vehicle_poses[i]) @ vehicle_poses[i - step]
        A.append(A_k)
        B_k = np.linalg.inv(lidar_poses_valid[i]) @ lidar_poses_valid[i - step]
        B.append(B_k)
    
    T_cali = solve_hand_eye_iterative(A, B)
    # T_cali = solve_hand_eye(A, B)
    return T_cali, vehicle_poses, aligned_traj_dict

if __name__ == "__main__":
    cfg = load_config("config/default.yaml")
    data_loader = SLAMDataLoader(cfg)
    OdometrySolver = KissICPSolver(cfg)
    coord_transform = SLAMCoordTransform(cfg)

    gps_dict = data_loader.load_all_gps("mapping_van_2026")
    
    ouster_bags = data_loader.discover_bags("mapping_van_OusterO1")
    if not ouster_bags:
        logger.error("No bag folders found. Exiting.")

    ouster_bag_idx = 7
    lidar_index_info = data_loader.load_lidar_index(ouster_bags[ouster_bag_idx].name)
    # lidar_timestamps_ns = (lidar_index_info['first_valid_column_timestamp'].values + 
    #                        lidar_index_info['last_valid_column_timestamp'].values) / 2
    lidar_timestamps_ns = lidar_index_info['first_valid_column_timestamp'].values
                         
    poses = []
    for i in range(len(lidar_index_info)):
        LiDAR_hash_tag = lidar_index_info["LiDAR_hash"][i]
        scan_points = data_loader.load_scan(LiDAR_hash_tag)
        last_pose = OdometrySolver.register_frame(scan_points)
        poses.append(last_pose)

    T_lidar_to_vehicle, T_vehicle_to_enu, aligned_traj_dict = calibrate(
        gps_dict, np.array(poses), lidar_timestamps_ns, coord_transform, step = 15)

    t = T_lidar_to_vehicle[:3, 3]
    R = T_lidar_to_vehicle[:3, :3]
    euler = Rotation.from_matrix(R).as_euler('xyz', degrees=True)
    logger.info(f"=== Calibration Result ===")
    logger.info(f"  Translation:")
    logger.info(f"    X: {t[0]*100:.2f} cm")
    logger.info(f"    Y: {t[1]*100:.2f} cm")
    logger.info(f"    Z: {t[2]*100:.2f} cm")
    logger.info(f"  Rotation:")
    logger.info(f"    Roll : {euler[0]:.2f} deg")
    logger.info(f"    Pitch: {euler[1]:.2f} deg")
    logger.info(f"    Yaw  : {euler[2]:.2f} deg")

    T_lidar_to_enu_from_gps = T_vehicle_to_enu @ T_lidar_to_vehicle
    p_lidar_enu_from_gps = T_lidar_to_enu_from_gps[:, :3, 3]
    p_vehicle_enu = T_vehicle_to_enu[:, :3, 3]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.plot(aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][:, 0],
            aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][:, 1],
            aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][:, 2], label='Rear Right GPS')
    ax.plot(p_vehicle_enu[:, 0], p_vehicle_enu[:, 1], p_vehicle_enu[:, 2], label='Vehicle (GPS)')
    ax.plot(p_lidar_enu_from_gps[:, 0], p_lidar_enu_from_gps[:, 1],
            p_lidar_enu_from_gps[:, 2], label='LiDAR projected from GPS')

    ax.scatter(aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][0, 0],
               aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][0, 1],
               aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][0, 2], color='g', marker='o', s=100)
    ax.scatter(p_vehicle_enu[0, 0], p_vehicle_enu[0, 1], p_vehicle_enu[0, 2], color='g', marker='o', s=100)
    ax.scatter(p_lidar_enu_from_gps[0, 0], p_lidar_enu_from_gps[0, 1], p_lidar_enu_from_gps[0, 2], color='g', marker='o', s=100)

    ax.scatter(aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][-1, 0],
               aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][-1, 1],
               aligned_traj_dict["GPS_SparkFun_RearRight_GGA"][-1, 2], color='r', marker='x', s=120)
    ax.scatter(p_vehicle_enu[-1, 0], p_vehicle_enu[-1, 1], p_vehicle_enu[-1, 2], color='r', marker='x', s=120)
    ax.scatter(p_lidar_enu_from_gps[-1, 0], p_lidar_enu_from_gps[-1, 1], p_lidar_enu_from_gps[-1, 2], color='r', marker='x', s=120)

    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Up (m)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_box_aspect([1, 1, 0.2])
    plt.show()