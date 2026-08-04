import pandas as pd
import numpy as np
from src.utils.config_loader import load_config
from src.utils.data_loader import SLAMDataLoader
from src.utils.logger import get_logger
from kiss_icp.kiss_icp import KissICP
from kiss_icp.config import KISSConfig
from kiss_icp.config.config import MappingConfig
from src.preprocessing.coord_transform import SLAMCoordTransform
import time
import matplotlib.pyplot as plt

logger = get_logger(__name__)

class KissICPSolver:
    def __init__(self, config: dict):
        self.config = config
        self.kiss_config = KISSConfig()
        self.kiss_config.data.max_range = 100
        self.kiss_config.data.min_range = 0.5
        self.kiss_config.data.deskew = True 
        self.kiss_config.mapping = MappingConfig(voxel_size = 2.0, max_points_per_voxel = 20)
        self.kiss = KissICP(self.kiss_config)
    
    def register_frame(self, points: np.ndarray) -> np.ndarray:
        points_xyz = points[:, :3]  # Extract XYZ coordinates
        timestamps = points[:, 4]  # Extract timestamps if available
        
        self.kiss.register_frame(points_xyz, timestamps)

        return self.kiss.last_pose
    
    def find_start_frame(self, lidar_index_info: pd.DataFrame, motion_start_time_ns: int) -> int:
        # Find the index of the first LiDAR scan that has a timestamp greater than or equal to motion_start_time_ns
        lidar_timestamps = lidar_index_info['first_valid_column_timestamp'].values
        indices = np.where(lidar_timestamps >= motion_start_time_ns)[0]
        if len(indices) == 0:
            raise ValueError("No LiDAR scan found with a timestamp greater than or equal to the motion start time.")
        lidar_start_index = indices[0]
        return lidar_start_index
        


if __name__ == "__main__":
    cfg = load_config("config/default.yaml")
    data_loader = SLAMDataLoader(cfg)
    OdometrySolver = KissICPSolver(cfg)
    coord_transform = SLAMCoordTransform(cfg)

    main_bags = data_loader.discover_bags("mapping_van_2026")
    if not main_bags:
        logger.error("No bag folders found. Exiting.")
    else:
        logger.debug(f"Discovered bag folders: {main_bags}")

    main_bag_idx = 0
    
    gps_files = data_loader.discover_gps(main_bags[main_bag_idx].name)
    gps_data = data_loader.load_gps(main_bags[main_bag_idx].name, gps_files[0].name)
    motion_start_info = coord_transform.find_motion_start(gps_data, speed_threshold=3, lock_status=6) 
    logger.info(f"Found motion start at index {motion_start_info['motion_start_index']} with timestamp {motion_start_info['motion_start_time_ns']} ns")

    ouster_bags = data_loader.discover_bags("mapping_van_OusterO1")
    if not ouster_bags:
        logger.error("No bag folders found. Exiting.")
    else:
        logger.debug(f"Discovered bag folders: {ouster_bags}")

    ouster_bag_idx = 1
    lidar_index_info = data_loader.load_lidar_index(ouster_bags[ouster_bag_idx].name)
    lidar_start_index = OdometrySolver.find_start_frame(lidar_index_info, motion_start_info['motion_start_time_ns'])
    
    poses = []
    t0 = time.time()
    for i in range(lidar_start_index, len(lidar_index_info)):
        
        LiDAR_hash_tag = lidar_index_info["LiDAR_hash"][i]
        scan_points = data_loader.load_scan(LiDAR_hash_tag)
        
        last_pose = OdometrySolver.register_frame(scan_points)
        poses.append(last_pose)
        logger.debug(f"Frame {i}: position = {last_pose[:3, 3]}")

    t1 = time.time()
    poses = np.array(poses)  # (N, 3)
    logger.debug(f"Total time: {t1-t0:.2f}s")
    logger.info(f"Total frames: {len(poses)}")
    logger.info(f"Total distance: {np.sum(np.linalg.norm(np.diff(poses, axis=0), axis=1)):.2f} m")

    positions = poses[:, :3, 3] # Extract translation components
    plt.figure(figsize=(8, 6))
    plt.plot(positions[:, 0], positions[:, 1], linewidth=1.5)
    plt.scatter(positions[0, 0], positions[0, 1], c='green', s=100, label='Start')
    plt.scatter(positions[-1, 0], positions[-1, 1], c='red', s=100, label='End')
    plt.xlabel("East (m)")
    plt.ylabel("North (m)")
    plt.title("LiDAR Odometry Trajectory")
    plt.legend()
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.show()