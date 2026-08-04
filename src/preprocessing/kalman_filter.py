from abc import ABC, abstractmethod
import filterpy
import numpy as np
import math

class BaseFilter(ABC):

    def __init__(self, cfg, state_dim: int = 9):
        self.cfg = cfg
        self.x = np.zeros(state_dim) # state vector: [p, v, euler]
        self.P = np.eye(state_dim) # state covariance
        self.initialized = False


    @abstractmethod
    def initialize(self, p_init: np.ndarray, 
                   v_init: np.ndarray, 
                   euler_init: np.ndarray, 
                   P_init: np.ndarray = None):
        pass

    @abstractmethod
    def predict(self, accel, gyro, dt):
        """IMU prediction step"""
        pass

    @abstractmethod
    def update(self, measurement, R):
        """GPS update step"""
        pass

    @abstractmethod
    def pose(self) -> np.ndarray:
        """Current pose as 4x4 T matrix"""
        pass



class EKF(BaseFilter):

    def __init__(self, cfg, state_dim: int = 9):
        super().__init__(cfg, state_dim)
        self.Q_accel = np.diag([0.1, 0.01, 0.01])
        self.Q_gyro = np.diag([0.0006, 0.0006, 0.0006])
        self.g_enu = np.array([0.0, 0.0, -9.81])
        self.R_IMU_to_Vehicle = np.array(self.cfg["calibration"]["ouster_lidar"]["R_mat"])
    
    def _get_Q(self, dt):
        Q = np.zeros((9, 9))
        Q[0:3, 0:3] = 0.25 * self.Q_accel * dt**4
        Q[0:3, 3:6] = 0.5  * self.Q_accel * dt**3
        Q[3:6, 0:3] = 0.5  * self.Q_accel * dt**3
        Q[3:6, 3:6] = self.Q_accel * dt**2
        Q[6:9, 6:9] = self.Q_gyro * dt**2
        return Q
    

    def _compute_F(self, accel_vehicle: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute state transition Jacobian F (9x9).
        
        State: x = [px, py, pz, vx, vy, vz, roll, pitch, yaw]
        
        Non-zero blocks:
            F[0:3, 3:6] = I * dt          (position from velocity)
            F[3:6, 6:9] = dR_da * dt      (velocity from orientation)
        
        Rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
        a_ENU = R @ accel_vehicle
        We need: d(R @ a) / d(roll), d(R @ a) / d(pitch), d(R @ a) / d(yaw)
        """
        # roll  = self.x[6]
        # pitch = self.x[7]
        # yaw   = self.x[8]
        roll, pitch, yaw = self.x[6:9]
        sr, cr = np.sin(roll),  np.cos(roll)
        sp, cp = np.sin(pitch), np.cos(pitch)
        sy, cy = np.sin(yaw),   np.cos(yaw)
        
        ax, ay, az = accel_vehicle


        # -------------------------
        # dRx/d(roll):
        # [0,   0,   0]
        # [0, -sr, -cr]
        # [0,  cr, -sr]
        # -------------------------
        dRx_droll = np.array([
            [0,   0,   0],
            [0, -sr, -cr],
            [0,  cr, -sr]
        ])

        # -------------------------
        # dRy/d(pitch):
        # [-sp,  0,  cp]
        # [  0,  0,   0]
        # [-cp,  0, -sp]
        # -------------------------
        dRy_dpitch = np.array([
            [-sp,  0,  cp],
            [  0,  0,   0],
            [-cp,  0, -sp]
        ])

        # -------------------------
        # dRz/d(yaw):
        # [-sy, -cy,  0]
        # [ cy, -sy,  0]
        # [  0,   0,  0]
        # -------------------------
        dRz_dyaw = np.array([
            [-sy, -cy,  0],
            [ cy, -sy,  0],
            [  0,   0,  0]
        ])

        # Build individual rotation matrices
        Rx = np.array([
            [1,   0,   0],
            [0,  cr, -sr],
            [0,  sr,  cr]
        ])
        Ry = np.array([
            [ cp,  0, sp],
            [  0,  1,  0],
            [-sp,  0, cp]
        ])
        Rz = np.array([
            [cy, -sy,  0],
            [sy,  cy,  0],
            [ 0,   0,  1]
        ])


        dR_droll  = Rz @ Ry @ dRx_droll
        dR_dpitch = Rz @ dRy_dpitch @ Rx
        dR_dyaw   = dRz_dyaw @ Ry @ Rx

        

        da_droll  = dR_droll  @ accel_vehicle  # (3,)
        da_dpitch = dR_dpitch @ accel_vehicle  # (3,)
        da_dyaw   = dR_dyaw   @ accel_vehicle  # (3,)

        # -------------------------
        # Assemble F = I + A * dt
        # A[0:3, 3:6] = I        (dp/dv)
        # A[3:6, 6]   = da_droll  (dv/droll)
        # A[3:6, 7]   = da_dpitch (dv/dpitch)
        # A[3:6, 8]   = da_dyaw   (dv/dyaw)
        # -------------------------
        F = np.eye(9)
        
        # position depends on velocity
        F[0:3, 3:6] = np.eye(3) * dt
        
        # p depends on attitude through acceleration
        F[0:3, 6] = 0.5 * da_droll  * dt**2
        F[0:3, 7] = 0.5 * da_dpitch * dt**2
        F[0:3, 8] = 0.5 * da_dyaw   * dt**2

        # v depends on attitude through acceleration
        F[3:6, 6] = da_droll  * dt
        F[3:6, 7] = da_dpitch * dt
        F[3:6, 8] = da_dyaw   * dt

        return F


    
    def initialize(self, p_init: np.ndarray, 
                   v_init: np.ndarray, 
                   euler_init: np.ndarray, 
                   P_init: np.ndarray = None):
        
        self.x[0:3] = p_init
        self.x[3:6] = v_init
        self.x[6:9] = euler_init
        self.P = P_init if P_init is not None else (np.diag([0.0004, 0.0004, 0.04, 1.0, 1.0, 1.0, 0.001, 0.11, 0.01]))
        self.initialized = True
        

    def predict(self, accel_IMU, gyro_IMU, dt):
        """IMU prediction step"""
        if not self.initialized:
            raise RuntimeError("EKF not initialized")
        
        accel_IMU = accel_IMU.reshape(3, 1)
        gyro_IMU = gyro_IMU.reshape(3, 1)
        # Update euler state with euler rates from gyro
        roll, pitch, yaw = self.x[6:9]
        gyro_vehicle = self.R_IMU_to_Vehicle @ gyro_IMU.flatten()

        euler_rates = self.body_rates_to_euler_rates(roll, pitch, yaw) @ gyro_vehicle
        new_euler = self.x[6:9] + euler_rates * dt
        # new_euler = self.x[6:9]
        new_roll, new_pitch, new_yaw = new_euler
        R_vehicle_to_ENU = self.euler_to_rotation(new_roll, new_pitch, new_yaw)

        # transform accel to ENU
        accel_vehicle = self.R_IMU_to_Vehicle @ accel_IMU.flatten()
        F = self._compute_F(accel_vehicle.flatten(), dt)
        accel_ENU = R_vehicle_to_ENU @ accel_vehicle
        a_true = accel_ENU + self.g_enu

        # update state
        self.x[0:3] += self.x[3:6] * dt
        # self.x[0:3] += self.x[3:6] * dt + 0.5 * a_true * dt * dt
        self.x[3:6] += a_true * dt
        # self.x[6:9] = new_euler
        self.x[6:9] = (new_euler + np.pi) % (2 * np.pi) - np.pi  # wrap angles to [-π, π]


        

        Q = self._get_Q(dt)

        self.P = F @ self.P @ F.T + Q





    def update(self, vehicle_pose, R):
        """GPS update step"""
        if not self.initialized:
            raise RuntimeError("EKF not initialized")
        
        z = vehicle_pose.copy()

        H = np.zeros((6, 9))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 6:9] = np.eye(3)
        # H = np.zeros((3, 9))
        # H[0:3, 0:3] = np.eye(3)
        # H[3:6, 6:9] = np.eye(3)

        y = z - H @ self.x
        # wrap angle residual, especially yaw
        y[3:6] = (y[3:6] + np.pi) % (2 * np.pi) - np.pi
        R_pos = R
        S = H @ self.P @ H.T + R_pos
   
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.x[6:9] = (self.x[6:9] + np.pi) % (2 * np.pi) - np.pi  # wrap angles to [-π, π]
        I = np.eye(9)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T

        return True
    
    def update_position_only(self, z_pos, R_pos):
        H = np.zeros((3, 9))
        H[0:3, 0:3] = np.eye(3)
        y = z_pos - H @ self.x
        S = H @ self.P @ H.T + R_pos
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(9)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R_pos @ K.T


    def pose(self) -> np.ndarray:
        """Current pose as 4x4 T matrix"""
        p = self.x[0:3]
        roll, pitch, yaw = self.x[6:9]

        R = self.euler_to_rotation(roll, pitch, yaw)

        T = np.eye(4)
        T[0:3, 0:3] = R
        T[0:3, 3] = p
        return T

    def euler_to_rotation(self, roll, pitch, yaw):
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        Rx = np.array([
            [1, 0, 0],
            [0, cr, -sr],
            [0, sr, cr]
        ])

        Ry = np.array([
            [cp, 0, sp],
            [0, 1, 0],
            [-sp, 0, cp]
        ])

        Rz = np.array([
            [cy, -sy, 0],
            [sy, cy, 0],
            [0, 0, 1]
        ])

        return Rz @ Ry @ Rx

    def body_rates_to_euler_rates(self, roll, pitch, yaw):
        cr, sr = np.cos(roll), np.sin(roll)
        
        cp, sp = np.cos(pitch), np.sin(pitch)
        if abs(cp) < 1e-6:
            cp = np.sign(cp) * 1e-6
        # Transformation matrix from body rates to euler rates
        T = np.array([
            [1, sr * sp / cp, cr * sp / cp],
            [0, cr, -sr],
            [0, sr / cp, cr / cp]
        ])

        return T
    
    @property
    def state(self) -> np.ndarray:
        """Return current state vector [px, py, pz, vx, vy, vz, roll, pitch, yaw]"""
        return self.x.copy()

    @property  
    def position(self) -> np.ndarray:
        """Return current position in ENU (3,)"""
        return self.x[0:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        """Return current velocity in ENU (3,)"""
        return self.x[3:6].copy()

    @property
    def euler(self) -> np.ndarray:
        """Return current euler angles [roll, pitch, yaw] in radians"""
        euler = self.x[6:9].copy()
        euler = (euler + np.pi) % (2 * np.pi) - np.pi  # wrap only for output
        return euler