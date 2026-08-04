import pandas as pd
import numpy as np
from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import interp1d


logger = get_logger(__name__)


def compute_imu_timestamp_to_ns(df: pd.DataFrame, secs_col:str,
                            nsecs_col:str) -> pd.Series:
    if secs_col not in df.columns or nsecs_col not in df.columns:
        raise ValueError(f"DataFrame must contain columns '{secs_col}' and '{nsecs_col}'")
    return (df[secs_col] * 1_000_000_000 + df[nsecs_col]).values
    
def compute_gps_timestamp_to_ns(df: pd.DataFrame, secs_col:str = 'GPSSecs',
                            microsecs_col:str = 'GPSMicroSecs') -> pd.Series:
    if secs_col not in df.columns or microsecs_col not in df.columns:
        raise ValueError(f"DataFrame must contain columns '{secs_col}' and '{microsecs_col}'")
    return (df[secs_col] * 1_000_000_000 + df[microsecs_col] * 1_000).values

def check_timestamp_continuity(timestamps_ns: np.ndarray, sensor_frequency_hz: float, tolerance_ns: int = 10_000_000) -> bool:
    expected_interval_ns = int(1e9 / sensor_frequency_hz)
    intervals_ns = np.diff(timestamps_ns)
    discontinuities = np.where(np.abs(intervals_ns - expected_interval_ns) > tolerance_ns)[0]
    max_gap_ns = np.max(intervals_ns)
    if len(discontinuities) > 0:
        logger.warning(f"Found {len(discontinuities)} discontinuities in timestamps at indices: {discontinuities}")

    
    return {
        "is_continuous": len(discontinuities) == 0,
        "expected_interval_ns": expected_interval_ns,
        "intervals_ns": intervals_ns,
        "discontinuities": discontinuities,
        "max_gap_ns": max_gap_ns
    }

def compute_point_time_ns(first_timestamp_ns, points_sensor):
    point_relative_time = points_sensor['time'].astype(np.float64) * 1_000_000_000
    point_abs_time = first_timestamp_ns + point_relative_time
    return point_abs_time

def trim_gps_data_by_time(gps_data: pd.DataFrame, start_time_ns: int, end_time_ns: int, min_lock_status = 6) -> pd.DataFrame:
    gps_timestamps_ns = compute_gps_timestamp_to_ns(gps_data)
    mask = (gps_timestamps_ns >= start_time_ns) & \
            (gps_timestamps_ns <= end_time_ns) & \
            (gps_data['LockStatus'].values >= min_lock_status)
    trimmed_gps_data = gps_data[mask].reset_index(drop=True)
    trimmed_gps_data['timestamp_ns'] = gps_timestamps_ns[mask].copy()
    return trimmed_gps_data


        
def get_common_time_range(gps_dict: dict, lock_status: int = 6) -> tuple:
    first_valid_times = []
    end_times = []
    for gps_name, gps_data in gps_dict.items():
        gps_timestamps_ns = compute_gps_timestamp_to_ns(gps_data)
        
        LockStatus =  gps_data['LockStatus'].values[0:]
        valid_mask =  (LockStatus >= lock_status)
        valid_timestamps = gps_timestamps_ns[valid_mask]
        if len(valid_timestamps) == 0:
            raise ValueError(f"{gps_name}: no valid GPS data with LockStatus >= {lock_status}")
        first_valid_times.append(valid_timestamps[0])
        end_times.append(gps_timestamps_ns[-1])
        
    print (f"GPS streams time ranges:")
    for gps_name, (start_time, end_time) in zip(gps_dict.keys(), zip(first_valid_times, end_times)):
        print (f"  {gps_name}: {start_time} ns to {end_time} ns")
    common_start_time = max(first_valid_times)
    common_end_time = min(end_times)
    if common_start_time >= common_end_time:
        raise ValueError("No overlapping time range found among GPS streams")
    
    return common_start_time, common_end_time


def interpolate_tform_to_lidarpoints(target_timestamps_ns: np.ndarray,
                                      source_timestamps_ns: np.ndarray,
                                      poses: np.ndarray) -> np.ndarray:
    """
    Interpolate 4x4 poses to per-point timestamps using SLERP for rotation
    and linear interpolation for translation.

    Parameters
    ----------
    target_timestamps_ns : (N,) per-point timestamps (nanoseconds)
    source_timestamps_ns : (M,) pose timestamps (nanoseconds)
    poses                : (M, 4, 4) pose sequence

    Returns
    -------
    poses_interp : (N, 4, 4) interpolated poses
    """
    if not np.all(np.diff(source_timestamps_ns) > 0):
        raise ValueError("source_timestamps_ns must be strictly increasing")
    
    t_min = source_timestamps_ns[0]
    t_max = source_timestamps_ns[-1]
    target_clamped = np.clip(target_timestamps_ns, t_min, t_max)

    rotations = Rotation.from_matrix(poses[:, :3, :3])
    slerp = Slerp(source_timestamps_ns, rotations)
    R_interp = slerp(target_clamped).as_matrix()  # (N, 3, 3)

    # Translation: linear
    t_fn = interp1d(source_timestamps_ns, poses[:, :3, 3], axis=0)
    t_interp = t_fn(target_clamped)  # (N, 3)

    # Assemble (N, 4, 4)
    N = len(target_timestamps_ns)
    poses_interp = np.zeros((N, 4, 4))
    poses_interp[:, :3, :3] = R_interp
    poses_interp[:, :3, 3]  = t_interp
    poses_interp[:, 3, 3]   = 1.0

    return poses_interp

def generate_reference_timestamps(start_time_ns: int, end_time_ns: int, frequency_hz: float = 10.0) -> np.ndarray:
    interval_ns = int(1e9 / frequency_hz)
    timestamps_ns = np.arange(start_time_ns, end_time_ns + 1, interval_ns)
    return timestamps_ns


def interpolate_to_timestamps(
        target_timestamps_ns: np.ndarray,
        source_timestamps_ns: np.ndarray,
        source_values: np.ndarray,
        method: str = "linear",
        max_gap_ns: float = 1000_000_000,
        ) -> np.ndarray:

    source_timestamps_ns = np.asarray(source_timestamps_ns, dtype=np.float64)
    target_timestamps_ns = np.asarray(target_timestamps_ns, dtype=np.float64)
    source_values = np.asarray(source_values)

    if not np.all(np.diff(source_timestamps_ns) > 0):
        raise ValueError("source_timestamps_ns must be strictly increasing")

    scalar_input = source_values.ndim == 1
    if scalar_input:
        source_values = source_values[:, None]  # (N,) → (N,1)

    N = len(target_timestamps_ns)
    D = source_values.shape[1]
    result = np.full((N, D), np.nan)

    # compute nearest gap for ALL methods
    idx = np.searchsorted(source_timestamps_ns, target_timestamps_ns)
    idx_left  = np.clip(idx - 1, 0, len(source_timestamps_ns) - 1)
    idx_right = np.clip(idx,     0, len(source_timestamps_ns) - 1)
    gap_left  = np.abs(target_timestamps_ns - source_timestamps_ns[idx_left])
    gap_right = np.abs(target_timestamps_ns - source_timestamps_ns[idx_right])
    nearest_gap = np.minimum(gap_left, gap_right)
    valid_mask = nearest_gap <= max_gap_ns

    if method == "linear":
        f = interp1d(
            source_timestamps_ns, source_values,
            axis=0, bounds_error=False, fill_value=np.nan)
        result[valid_mask] = f(target_timestamps_ns[valid_mask])

    elif method == "nearest":
        use_left = gap_left <= gap_right
        nearest_idx = np.where(use_left, idx_left, idx_right)
        result[valid_mask] = source_values[nearest_idx[valid_mask]]

    else:
        raise ValueError(f"Unknown interpolation method: {method}")

    nan_count = np.sum(~valid_mask)
    if nan_count > 0:
        logger.warning(
            "interpolate_to_timestamps: %d/%d timestamps filled with NaN "
            "(nearest gap > %.0f ms)",
            nan_count, N, max_gap_ns / 1e6)

    return result.squeeze() if scalar_input else result

def align_gps(
            gps_dict: dict,
            target_timestamps_ns: np.ndarray,
            coord_transform,
            min_lock_status: int = 6) -> dict:

    start_time_ns = target_timestamps_ns[0]
    end_time_ns = target_timestamps_ns[-1]

    aligned_gps_dict = {}

    for gps_name, gps_data in gps_dict.items():
        trimmed = trim_gps_data_by_time(gps_data, start_time_ns, end_time_ns, min_lock_status=min_lock_status)

        aligned = {
            "timestamp_ns": target_timestamps_ns.copy(),
        }

        if len(trimmed) == 0:
            logger.error(f"{gps_name}: no valid GPS data after filtering")

            aligned["ENU"] = np.full((len(target_timestamps_ns), 3), np.nan)
            aligned["LockStatus"] = np.full(len(target_timestamps_ns), np.nan)
            aligned["HDOP"] = np.full(len(target_timestamps_ns), np.nan)
            aligned["NumOfSats"] = np.full(len(target_timestamps_ns), np.nan)
            aligned["BaseStationID"] = np.full(len(target_timestamps_ns), np.nan)

            aligned_gps_dict[gps_name] = aligned
            continue

        # 1. LLA -> ENU
        gps_enu = coord_transform.gps_to_enu(
            trimmed["Latitude"].values,
            trimmed["Longitude"].values,
            trimmed["Altitude"].values,
            alt_is_ellipsoidal=False,
        )

        aligned["ENU"] = interpolate_to_timestamps(
            target_timestamps_ns,
            trimmed["timestamp_ns"].values,
            gps_enu,
            method="linear",
            max_gap_ns=1000_000_000,
        )

        # Convert interpolated ENU back to LLA
        valid_enu_mask = ~np.any(np.isnan(aligned["ENU"]), axis=1)
        aligned["LLA"] = np.full((len(target_timestamps_ns), 3), np.nan)
        if np.any(valid_enu_mask):
            aligned["LLA"][valid_enu_mask] = coord_transform.enu_to_lla(
                aligned["ENU"][valid_enu_mask],
                alt_is_ellipsoidal=False
            )

        # 2. continuous quality fields
        for col in ["HDOP"]:
            if col in trimmed.columns:
                aligned[col] = interpolate_to_timestamps(
                    target_timestamps_ns,
                    trimmed["timestamp_ns"].values,
                    trimmed[col].values,
                    method="linear",
                    max_gap_ns=1000_000_000,
                )

        # 3. discrete status fields
        for col in ["LockStatus", "NumOfSats"]:
            if col in trimmed.columns:
                aligned[col] = interpolate_to_timestamps(
                    target_timestamps_ns,
                    trimmed["timestamp_ns"].values,
                    trimmed[col].values,
                    method="nearest",
                    max_gap_ns=1000_000_000,
                )
        
        if "BaseStationID" in trimmed.columns:
            idx = np.searchsorted(trimmed["timestamp_ns"].values, target_timestamps_ns)
            idx = np.clip(idx, 0, len(trimmed) - 1)
            aligned["BaseStationID"] = trimmed["BaseStationID"].values[idx]

        aligned_gps_dict[gps_name] = aligned

    # valid mask: all GPS receivers must have valid ENU
    valid_mask = np.ones(len(target_timestamps_ns), dtype=bool)

    n_fixed = np.zeros(len(target_timestamps_ns), dtype=int)
    for gps_name in gps_dict.keys():
        lock = aligned_gps_dict[gps_name].get("LockStatus", None)
        if lock is not None:
            n_fixed += (np.nan_to_num(lock, nan=0).astype(int) >= 6).astype(int) 

    for gps_name in gps_dict.keys():
        enu = aligned_gps_dict[gps_name]["ENU"]
        valid_mask &= ~np.any(np.isnan(enu), axis=1)

    logger.info(f"Valid GPS-aligned frames: {np.sum(valid_mask)}/{len(target_timestamps_ns)}")

    # apply mask
    for gps_name in gps_dict.keys():
        for key, value in aligned_gps_dict[gps_name].items():
            aligned_gps_dict[gps_name][key] = value[valid_mask]

    aligned_gps_dict["timestamps_ns"] = target_timestamps_ns[valid_mask]
    aligned_gps_dict["n_fixed"] = n_fixed[valid_mask] 


    return aligned_gps_dict


if __name__ == "__main__":
    from src.utils.data_loader import SLAMDataLoader
    cfg = load_config("config/default.yaml")
    data_loader = SLAMDataLoader(cfg)
    bag_folders = data_loader.discover_bags("mapping_van_2026")

    bag = bag_folders[0]
    imu_data = data_loader.load_imu(bag)  
    gps_files = data_loader.discover_gps(bag)
    gps_data = data_loader.load_gps(bag, gps_files[0].name)

    imu_timestamps_ns = compute_imu_timestamp_to_ns(imu_data, 'secs', 'nsecs')
    gps_timestamps_ns = compute_gps_timestamp_to_ns(gps_data, 'GPSSecs', 'GPSMicroSecs')
    imu_frequency_hz = cfg["sensors"]["imu"]["frequency"]
    gps_frequency_hz = cfg["sensors"]["GNSS"]["frequency"]
    imu_continuity = check_timestamp_continuity(imu_timestamps_ns.values, sensor_frequency_hz=imu_frequency_hz)
    gps_continuity = check_timestamp_continuity(gps_timestamps_ns.values, sensor_frequency_hz=gps_frequency_hz)

    gps_data_interp = interpolate_to_timestamps(imu_timestamps_ns.values, gps_timestamps_ns.values, gps_data[['Latitude', 'Longitude', 'Altitude']].values)
    print (gps_data_interp.head())
 
 