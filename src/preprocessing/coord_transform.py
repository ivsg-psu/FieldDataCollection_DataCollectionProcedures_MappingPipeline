import pandas as pd
import numpy as np
from src.utils.config_loader import load_config
from src.utils.data_loader import SLAMDataLoader
from src.utils.logger import get_logger
from pyproj import Transformer
import src.preprocessing.time_sync as time_sync
from scipy.stats import zscore
from scipy.spatial.transform import Rotation

logger = get_logger(__name__)


class SLAMCoordTransform:
    def __init__(self, config):
        self.bs = config["sensors"]["base_station"]
        self.R_rightgps_vehicle = config["calibration"]["gps"]["R_mat"]
        self.t_rightgps_vehicle = config["calibration"]["gps"]["translation"]
        self.baseStationLLA = self.bs["base_station_lla"]
        self.baseStationID = self.bs["base_station_id"]
        self.transformer_epplipsoidal_to_ecef = Transformer.from_crs("epsg:4326", "epsg:4978", always_xy=False)
        self.transformer_orthometric_to_ecef = Transformer.from_crs("epsg:4326+5773", "epsg:4978", always_xy=False)
 
    def lla_to_ecef(self, lat: np.ndarray, lon: np.ndarray, alt: np.ndarray, alt_is_ellipsoidal: bool = False) -> np.ndarray:
        if alt_is_ellipsoidal:
            transformer = self.transformer_epplipsoidal_to_ecef
        else:
            transformer = self.transformer_orthometric_to_ecef
        
        x, y, z = transformer.transform(lat, lon, alt)
        return np.vstack((x, y, z)).T

    def ecef_to_enu(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, baseStationLLA = None) -> np.ndarray:
        # Convert base station LLA to ECEF
        if baseStationLLA is None:
            baseStationLLA = self.baseStationLLA
        base_x, base_y, base_z = self.transformer_epplipsoidal_to_ecef.transform(baseStationLLA[0], baseStationLLA[1], baseStationLLA[2])
        # Compute ENU coordinates
        dx = x - base_x
        dy = y - base_y
        dz = z - base_z
        dX = np.column_stack([dx, dy, dz])
        lat_origin, lon_origin, _ = baseStationLLA
        lat = np.radians(lat_origin)
        lon = np.radians(lon_origin)
        R = np.array([
            [-np.sin(lon), np.cos(lon), 0],
            [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)],
            [np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]
        ])
        
        ENU = dX @ R.T
        return ENU
    

    def gps_to_enu(self, lat: np.ndarray, lon: np.ndarray, alt: np.ndarray, alt_is_ellipsoidal: bool = False, baseStationLLA = None) -> np.ndarray:
        if baseStationLLA is None:
            baseStationLLA = self.baseStationLLA
        
        ecef_coords = self.lla_to_ecef(lat, lon, alt, alt_is_ellipsoidal)
        enu_coords = self.ecef_to_enu(ecef_coords[:, 0], ecef_coords[:, 1], ecef_coords[:, 2], baseStationLLA)
        return enu_coords
    
    def compute_gps_speed_inENU(self,gps_data: pd.DataFrame) -> pd.DataFrame:
        gps_lat = gps_data['Latitude'].values
        gps_lon = gps_data['Longitude'].values  
        gps_atl = gps_data['Altitude'].values
        enu_coords = self.gps_to_enu(gps_lat, gps_lon, gps_atl, alt_is_ellipsoidal=True)
        dp_enu = np.diff(enu_coords, axis=0)
        gps_timestamps_ns = time_sync.compute_gps_timestamp_to_ns(gps_data, 'GPSSecs', 'GPSMicroSecs')
        dt_seconds = np.diff(gps_timestamps_ns) / 1e9
        speed_enu = np.linalg.norm(dp_enu, axis=1) / dt_seconds
        return speed_enu
    
    def enu_to_ecef(self, enu: np.ndarray, baseStationLLA=None) -> np.ndarray:
        """
        Convert ENU coordinates back to ECEF.
        
        Parameters
        ----------
        enu : (N, 3) ENU coordinates in metres
        
        Returns
        -------
        ecef : (N, 3) ECEF coordinates in metres
        """
        if baseStationLLA is None:
            baseStationLLA = self.baseStationLLA
        
        base_x, base_y, base_z = self.transformer_epplipsoidal_to_ecef.transform(
            baseStationLLA[0], baseStationLLA[1], baseStationLLA[2])
        
        lat_origin, lon_origin, _ = baseStationLLA
        lat = np.radians(lat_origin)
        lon = np.radians(lon_origin)
        
        # Same R as in ecef_to_enu
        R = np.array([
            [-np.sin(lon), np.cos(lon), 0],
            [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)],
            [np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]
        ])
        
        # ENU = dX @ R.T  →  dX = ENU @ R
        dX = enu @ R
        
        ecef = dX + np.array([base_x, base_y, base_z])
        return ecef


    def ecef_to_lla(self, ecef: np.ndarray, alt_is_ellipsoidal: bool = True) -> np.ndarray:
        """
        Convert ECEF coordinates to LLA.
        
        Parameters
        ----------
        ecef : (N, 3) ECEF coordinates
        
        Returns
        -------
        lla : (N, 3) [latitude, longitude, altitude]
        """
        if alt_is_ellipsoidal:
            transformer = Transformer.from_crs("epsg:4978", "epsg:4326", always_xy=False)
        else:
            transformer = Transformer.from_crs("epsg:4978", "epsg:4326+5773", always_xy=False)
        
        lat, lon, alt = transformer.transform(ecef[:, 0], ecef[:, 1], ecef[:, 2])
        return np.vstack((lat, lon, alt)).T


    def enu_to_lla(self, enu: np.ndarray, 
                alt_is_ellipsoidal: bool = True,
                baseStationLLA=None) -> np.ndarray:
        """
        Convert ENU coordinates to LLA.
        
        Parameters
        ----------
        enu : (N, 3) ENU coordinates in metres
        
        Returns
        -------
        lla : (N, 3) [latitude, longitude, altitude]
        """
        ecef = self.enu_to_ecef(enu, baseStationLLA)
        lla  = self.ecef_to_lla(ecef, alt_is_ellipsoidal)
        return lla

    def find_motion_start(self, gps_data: pd.DataFrame, 
                        speed_threshold: float = 0.5, lock_status: int = 6) -> dict:
        speed_enu = self.compute_gps_speed_inENU(gps_data)
        LockStatus =  gps_data['LockStatus'].values[1:]  # Align with speed_enu which is one element shorter
        valid_mask = (speed_enu > speed_threshold) & (LockStatus >= lock_status)
        indices = np.where(valid_mask)[0]
        if len(indices) == 0:
            raise ValueError("No motion start found with the given speed threshold.")
        motion_start_idx = indices[0] + 1  # +1 to align with original gps_data index
        gps_timestamps_ns = time_sync.compute_gps_timestamp_to_ns(gps_data, 'GPSSecs', 'GPSMicroSecs')
        motion_start_time_ns = gps_timestamps_ns[motion_start_idx]
        return {
            "motion_start_index": motion_start_idx,
            "motion_start_time_ns": motion_start_time_ns
        }

    def compute_local_gps(self, gps_data: pd.DataFrame) -> pd.DataFrame:
        gps_lat = gps_data['Latitude'].values
        gps_lon = gps_data['Longitude'].values  
        gps_atl = gps_data['Altitude'].values
        enu_coords = self.gps_to_enu(gps_lat, gps_lon, gps_atl, alt_is_ellipsoidal = True)
        local_gps_coords = enu_coords - enu_coords[0]  # Shift to local frame with the first GPS point as origin
        local_gps_df = pd.DataFrame({
            'timestamp_ns': time_sync.compute_gps_timestamp_to_ns(gps_data, 'GPSSecs', 'GPSMicroSecs'),
            'x': local_gps_coords[:, 0],
            'y': local_gps_coords[:, 1],
            'z': local_gps_coords[:, 2]
        })
        return local_gps_df

    def normalize(self, v):
        mag = np.linalg.norm(v ,axis = 1, keepdims = True)
        return v / mag
    
    def construct_gps_basis(self, aligned_traj_dict: dict, remove_outliers: bool = False, front_distance_threshold: float = 0.2) -> tuple:
        origin_gps_name = "GPS_SparkFun_RearRight_GGA"
        left_gps_name = "GPS_SparkFun_RearLeft_GGA"
        front_gps_name = "GPS_SparkFun_Front_GGA"
        required_gps = [origin_gps_name, left_gps_name, front_gps_name]
        if not all(name in aligned_traj_dict for name in required_gps):
            missing = [name for name in required_gps if name not in aligned_traj_dict]
            raise ValueError(f"Missing GPS data: {missing}")
        
        gps_origin_enu  = aligned_traj_dict[origin_gps_name]["ENU"]
        gps_rearleft_enu = aligned_traj_dict[left_gps_name]["ENU"]
        gps_front_enu = aligned_traj_dict[front_gps_name]["ENU"]

        # check the quality of the front GPS



        # calcualte vectors point from origin
        v_origin_left = gps_rearleft_enu - gps_origin_enu
        v_origin_front = gps_front_enu - gps_origin_enu

        front_dist = np.linalg.norm(v_origin_front, axis=1)
        front_nominal = np.median(front_dist)

        front_valid = np.abs(front_dist - front_nominal) < front_distance_threshold

        g_y = self.normalize(v_origin_left)
        g_z_raw = np.cross(v_origin_front, v_origin_left)
        g_z = self.normalize(g_z_raw)
        g_x = np.cross(g_y, g_z)

        invalid_mask = ~front_valid
        print(f"Number of invalid front GPS frames: {np.sum(invalid_mask)}")
        if np.any(invalid_mask):
            logger.info(f"Front GPS invalid for {np.sum(invalid_mask)} frames")
            g_z[invalid_mask] = np.array([0, 0, 1])
            g_x[invalid_mask] = np.cross(
                g_y[invalid_mask], 
                np.tile([0, 0, 1], (np.sum(invalid_mask), 1))
            )

        if remove_outliers:
            outliers = np.zeros(len(g_x), dtype = bool)
            for g in [g_x, g_y, g_z]:
                z = np.abs(zscore(g, axis=0))
                outliers |= np.any(z > 3, axis=1)
            
            mask = ~outliers
            g_x, g_y, g_z = g_x[mask], g_y[mask], g_z[mask]
    
        return g_x, g_y, g_z

    def construct_transform_gps_to_enu(self, aligned_traj_dict: dict, remove_outliers: bool = False) -> np.ndarray:
        g_x, g_y, g_z = self.construct_gps_basis(aligned_traj_dict)
        
        origin_gps_name = "GPS_SparkFun_RearRight_GGA"
        if origin_gps_name not in aligned_traj_dict:
            raise ValueError(f"Missing GPS data: {origin_gps_name}")
        N = len(g_x)
        T_gps_to_enu = np.zeros((N, 4, 4))
        gps_origin_enu  = aligned_traj_dict[origin_gps_name]["ENU"]

        
        T_gps_to_enu[:, :3, :3] = np.stack([g_x, g_y, g_z], axis=2)  
        T_gps_to_enu[:, :3,  3] = gps_origin_enu                    
        T_gps_to_enu[:,  3,  3] = 1.0

        return T_gps_to_enu
    
    def estimate_vehicle_pose(self, aligned_traj_dict: dict, remove_outliers: bool = False):
        T_rightgps_to_enu = self.construct_transform_gps_to_enu(aligned_traj_dict)

        T_rightgps_to_vehicle = np.zeros((4, 4))
        T_rightgps_to_vehicle[:3, :3] = self.R_rightgps_vehicle
        T_rightgps_to_vehicle[:3, 3] = self.t_rightgps_vehicle
        T_rightgps_to_vehicle[3, 3] = 1.0
        T_vehicle_to_enu = T_rightgps_to_enu @ np.linalg.inv(T_rightgps_to_vehicle)
        return T_vehicle_to_enu
    
    def T_to_pose(self, T: np.ndarray) -> tuple:
        """
        Convert 4x4 transform to [px, py, pz, roll, pitch, yaw].
        
        Parameters
        ----------
        T : (N, 4, 4) or (4, 4)
        
        Returns
        -------
        pose : (N, 6) or (6,) [px, py, pz, roll, pitch, yaw] in radians
        """
        if T.ndim == 2:
            # single pose
            p = T[:3, 3]
            euler = Rotation.from_matrix(T[:3, :3]).as_euler('zyx')[::-1]  # roll pitch yaw
            return np.concatenate([p, euler])
        else:
            # batch (N, 4, 4)
            p = T[:, :3, 3]  # (N, 3)
            euler = Rotation.from_matrix(T[:, :3, :3]).as_euler('zyx', degrees=False)[:, ::-1]  # (N, 3) roll pitch yaw
            return np.hstack([p, euler])  # (N, 6)
    
    def estimate_vehicle_velocity(self, vehicle_poses: np.ndarray, 
                               timestamp_ns: np.ndarray) -> np.ndarray:
        """
        Estimate vehicle velocity from pose sequence.
        
        Parameters
        ----------
        vehicle_poses : (N, 4, 4) vehicle poses in ENU
        timestamp_ns  : (N,) timestamps in nanoseconds
        
        Returns
        -------
        velocity : (N, 3) velocity vectors in ENU (m/s)
        """
        positions = vehicle_poses[:, :3]  # (N, 3)
        dt = np.diff(timestamp_ns) / 1e9     # (N-1,)
        
        dp = np.diff(positions, axis=0)       # (N-1, 3)
        v  = dp / dt[:, None]                 # (N-1, 3)
        
        # forward fill: pad first frame with first valid velocity
        velocity = np.vstack([v[0:1], v])     # (N, 3)
        
        return velocity




if __name__ == "__main__":
    config = load_config("config/default.yaml")
    data_loader = SLAMDataLoader(config)
    coord_transform = SLAMCoordTransform(config)

    bags = data_loader.discover_bags("mapping_van_2026")
    test_bag = bags[0]
    gps_files = data_loader.discover_gps(test_bag.name)
    gps_data = data_loader.load_gps(test_bag.name, gps_files[0].name)

    gps_timestamps_ns = time_sync.compute_gps_timestamp_to_ns(gps_data, 'GPSSecs', 'GPSMicroSecs')

    gps_lat = gps_data['Latitude'].values
    gps_lon = gps_data['Longitude'].values  
    gps_atl = gps_data['Altitude'].values
    enu_coords = coord_transform.gps_to_enu(gps_lat, gps_lon, gps_atl, alt_is_ellipsoidal=False)
    logger.info(f"Transformed GPS coordinates to ENU, shape: {enu_coords.shape}")
    print(enu_coords[:5])

    speed_enu = coord_transform.compute_gps_speed_inENU(gps_data)
    logger.info(f"Computed GPS speed in ENU, shape: {speed_enu.shape}")
    print(speed_enu[:5])

    motion_start_info = coord_transform.find_motion_start(gps_data, speed_threshold=3, lock_status=6) 
    logger.info(f"Found motion start at index {motion_start_info['motion_start_index']} with timestamp {motion_start_info['motion_start_time_ns']} ns")