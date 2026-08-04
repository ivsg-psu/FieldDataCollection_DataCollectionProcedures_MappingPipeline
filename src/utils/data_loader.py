from pathlib import Path
import pandas as pd
import numpy as np
from src.utils.logger import get_logger
from plyfile import PlyData
import numpy as np
from src.utils.config_loader import load_config
from src.preprocessing import time_sync

logger = get_logger(__name__)

class SLAMDataLoader:
    def __init__(self, cfg: dict):
        
        self.parsed_data_root = Path(cfg["paths"]["parsed_data_root"])
        self.hash_ouster_root = Path(cfg["paths"]["hash_ouster_root"])
        self.hash_velodyne_root = Path(cfg["paths"]["hash_velodyne_root"])


    def load_imu(self, bag_folder: str):
        bag_path = self.parsed_data_root/bag_folder
        imu_topic = list(bag_path.glob("*imu.csv"))
        if not imu_topic:
            raise FileNotFoundError(f"IMU data file not found in {bag_path}")
        imu_path = imu_topic[0]
        logger.debug(f"Loading IMU data from {imu_path}")
        imu_data = pd.read_csv(imu_path)
        # logger.info(f"IMU data loaded successfully, shape: {imu_data.shape}")
        imu_data = imu_data.rename(columns={
        'x':   'orientation_x',
        'y':   'orientation_y',
        'z':   'orientation_z',
        'w':   'orientation_w',
        'x.1': 'gyro_x',
        'y.1': 'gyro_y',
        'z.1': 'gyro_z',
        'x.2': 'accel_x',
        'y.2': 'accel_y',
        'z.2': 'accel_z',
        })
        return imu_data
    
    def load_all_imu(self, bag_prefix: str = "mapping_van_") -> pd.DataFrame:
        all_imu = []
        for bag_folder in self.discover_bags(bag_prefix):
            try:
                imu_data = self.load_imu(bag_folder.name)
                all_imu.append(imu_data)
            except FileNotFoundError:
                logger.warning(f"No IMU data found in {bag_folder.name}")
                continue
        
        if not all_imu:
            raise FileNotFoundError(f"No IMU data found for prefix {bag_prefix}")
        
        imu_df = pd.concat(all_imu, ignore_index=True)
        imu_df["timestamp_ns"] = time_sync.compute_imu_timestamp_to_ns(imu_df, 'secs', 'nsecs')
        imu_df = imu_df.sort_values("timestamp_ns").reset_index(drop=True)
        imu_df = imu_df.drop_duplicates(subset="timestamp_ns", keep="first").reset_index(drop=True)
        
        logger.info(f"Loaded {len(imu_df)} IMU frames from {len(all_imu)} bags")
        return imu_df
    
    def load_gps(self, bag_folder: str, gps_topic: str):
        gps_path = self.parsed_data_root/bag_folder/gps_topic
        logger.debug(f"Loading GPS data from {gps_path}")
        if not gps_path.exists():
            raise FileNotFoundError(f"GPS data file not found: {gps_path}")
        gps_data = pd.read_csv(gps_path)
        logger.debug(f"GPS data loaded successfully, shape: {gps_data.shape}")
        return gps_data
    
    def load_all_gps(self, bag_prefix: str = "mapping_van_"):
        gps_dict = {}
        for bag_folder in self.discover_bags(bag_prefix):
            gps_files = self.discover_gps(bag_folder)
            for gps_file in gps_files:
                gps_name = gps_file.stem
                gps_name = gps_name.replace("_slash_","")

                gps_data = self.load_gps(bag_folder.name, gps_file.name)
                if gps_name not in gps_dict:
                    gps_dict[gps_name] = gps_data
                else:
                    gps_dict[gps_name] = pd.concat([gps_dict[gps_name], gps_data], ignore_index=True)
        
        # Sort each GPS stream by timestamp after all bags are merged
        for gps_name, gps_data in gps_dict.items():
            gps_data = gps_data.copy()

            gps_data["timestamp_ns"] = time_sync.compute_gps_timestamp_to_ns(gps_data)

            gps_data = gps_data.sort_values("timestamp_ns")
            gps_data = gps_data.drop_duplicates(
                subset="timestamp_ns",
                keep="first"
            )
            gps_data = gps_data.reset_index(drop=True)

            gps_dict[gps_name] = gps_data
            print(f"Loaded GPS stream '{gps_name}' with {len(gps_data)} entries")
  
        return gps_dict

    def discover_gps(self, bag_folder: str):
        bag_path = self.parsed_data_root/bag_folder
        gps_files = list(bag_path.glob("*GGA.csv"))
        if not gps_files:
            logger.warning(f"No GPS files found in {bag_path}")
            return []
        return gps_files
    
    def discover_bags(self, bag_prefix: str = "mapping_van_"):
        bagFolders = list(self.parsed_data_root.glob(bag_prefix + "*"))
        if not bagFolders:
            logger.warning(f"No bag folders found with prefix {bag_prefix} in {self.parsed_data_root}")
            return []
        return bagFolders
        
    
    def load_lidar_index(self, bag_folder: str, lidar_suffix: str):
        bag_path = self.parsed_data_root/bag_folder

        lidar_topic = list(bag_path.glob("*" + lidar_suffix))
        if not lidar_topic:
            raise FileNotFoundError(f"Lidar data file not found in {bag_path}")
        lidar_path = lidar_topic[0]
        logger.info(f"Loading Lidar data from {lidar_path}")
        lidar_index_info = pd.read_csv(lidar_path)
        logger.info(f"Lidar data loaded successfully, shape: {lidar_index_info.shape}")
        return lidar_index_info
    
    def load_all_lidar_index(self, bag_prefix: str, 
                          lidar_type: str = "ouster") -> pd.DataFrame:
        """
        Load and concatenate all LiDAR index files across bags.
        
        Parameters
        ----------
        bag_prefix  : bag folder prefix
        lidar_type  : "ouster" or "velodyne"
        """
        if lidar_type == "ouster":
            suffix = "lidar_packets.txt"
            time_col = "first_valid_column_timestamp"
        elif lidar_type == "velodyne":
            suffix = "velodyne_packets.txt"
            time_col = "Device Time (nanoseconds)"
        else:
            raise ValueError(f"Unknown lidar_type: {lidar_type}")
        
        all_index = []
        for bag_folder in self.discover_bags(bag_prefix):
            try:
                index = self.load_lidar_index(bag_folder.name, suffix)
                index.columns = index.columns.str.strip()
                all_index.append(index)
            except FileNotFoundError:
                logger.warning(f"No LiDAR index found in {bag_folder.name}")
                continue
        
        if not all_index:
            raise FileNotFoundError(f"No LiDAR index found for prefix {bag_prefix}")
        
        lidar_index_df = pd.concat(all_index, ignore_index=True)
        lidar_index_df = lidar_index_df.sort_values(time_col).reset_index(drop=True)
        lidar_index_df = lidar_index_df.drop_duplicates(subset=time_col, keep="first").reset_index(drop=True)
        
        logger.info(f"Loaded {len(lidar_index_df)} LiDAR scans from {len(all_index)} bags [{lidar_type}]")
        return lidar_index_df, time_col
    
    def load_scan(self, md5: str, load_npy: bool = True,
                  hash_root: Path = None) -> np.ndarray:
        
        root = hash_root if hash_root is not None else self.hash_ouster_root

        if load_npy:
            scan_path = root / md5[:2] / md5[2:4] / (md5 + ".npy")
            if not scan_path.exists():
                raise FileNotFoundError(f"Scan file not found: {scan_path}")
            logger.debug("Loading scan from %s", scan_path)
            return np.load(scan_path)
        else:
            scan_path = root / md5[:2] / md5[2:4] / (md5 + ".ply")
            if not scan_path.exists():
                raise FileNotFoundError(f"Scan file not found: {scan_path}")
            logger.debug("Loading scan from %s", scan_path)
            ply_data = PlyData.read(str(scan_path))
            v = ply_data["vertex"]
            return np.column_stack((
                v["x"], v["y"], v["z"],
                v["intensity"], v["timestamp"], v["raw_signal"],
                v["ring"], v["frame_id"], v["column_id"]
            ))
    
    def load_calibration(self, sensor_name) -> np.ndarray:

        T = np.array(self.cfg["calibration"][sensor_name]["T"])
        assert T.shape == (4, 4), "T must be 4x4"
        logger.info("Loaded T_sensor_to_vehicle")
        logger.info(f"  Translation: {T[:3, 3]*100} cm")
        return T


if __name__ == "__main__":
    
    config = load_config("config/default.yaml")
    data_loader = SLAMDataLoader(config)
    bag_folders = data_loader.discover_bags("mapping_van_2026")

    gps_dict = data_loader.load_all_gps("mapping_van_2026")
    for gps_name, gps_data in gps_dict.items():
        logger.info(f"GPS dataset '{gps_name}' loaded with shape: {gps_data.shape}")
    

