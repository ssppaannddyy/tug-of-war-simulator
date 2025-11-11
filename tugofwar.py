import numpy as np
import json

results = []

class TugOfWar:
    def __init__(self, rope_length=41, player_strength_mean=600, player_mass=75,
                 file_lock=None, silent=True, gno=0, players=8, rlen=1):
        self.rope_length = rope_length
        self.center_index = rope_length // 2
        self.position = self.center_index
        self.team_mass = player_mass * players
        self.mass = 100 + 2 * self.team_mass
        self.g = 9.81
        self.team_strength_mean = player_strength_mean * players
        self.team_strength_stddev = self.team_strength_mean * 0.1
        self.winThreshold = self.rope_length // 4
        self.adv = rope_length // 6
        self.Awin = False
        self.dt = rlen
        self.dragCoeff = 0.5 * 1.225 * 0.82 * 0.00795  # rho * Cd * A
        self.file_lock = file_lock
        self.silent = silent
        self.gno = gno
        self.dev = 0
        self.devArr, self.velArr, self.accArr, self.dispArr = [], [], [], []
        self.timeElapsed, self.step = np.float64(0), np.int64(0)
        self.force_A, self.force_B = np.float64(0), np.float64(0)
        self.mu = 0.4
        self.kfA = np.random.uniform(0.001, 0.005)
        self.kfB = np.random.uniform(0.001, 0.005)

    def get_forces(self, fatigueA, fatigueB):
        if self.force_A == 0 and self.force_B == 0:
            self.force_A = np.random.normal(self.team_strength_mean, self.team_strength_stddev)
            self.force_B = np.random.normal(self.team_strength_mean, self.team_strength_stddev)
        else:
            self.force_A = 0.5 * self.force_A + 0.5 * np.random.normal(self.team_strength_mean, self.team_strength_stddev)
            self.force_B = 0.5 * self.force_B + 0.5 * np.random.normal(self.team_strength_mean, self.team_strength_stddev)

        def modify(force, team):
            coordination = np.random.normal(1.0, 0.05)
            jerk = np.random.choice([1.0, 1.1, 1.2, 1.25], p=[0.9, 0.09, 0.009, 0.001])
            multi = 1.0
            if team == 'A' and self.dev < -self.adv:
                multi += np.tanh(abs(self.dev) / self.center_index) * 0.1
            elif team == 'B' and self.dev > self.adv:
                multi += np.tanh(abs(self.dev) / self.center_index) * 0.1
            return force * coordination * jerk * multi

        return modify(self.force_A, 'A') * fatigueA, modify(self.force_B, 'B') * fatigueB

    def apply_friction(self, F_net_raw):
        N = 2 * self.team_mass * self.g
        F_s = self.mu * N * 1.2    
        F_k = self.mu * N           

        if abs(F_net_raw) < F_s:
            slip_ratio = abs(F_net_raw) / F_s
            return F_net_raw * slip_ratio * np.random.normal(0.9, 0.05)
        else:
            F_k_eff = F_k * np.random.normal(1.0, 0.1)
            return F_net_raw - np.sign(F_net_raw) * F_k_eff

    def draw_rope(self, pos):
        rope = ['-'] * self.rope_length
        idx = int(round(max(min(pos, self.rope_length - 1), 0)))
        rope[idx] = 'O'
        return ''.join(rope)

    def run(self):
        if not self.silent:
            print("Tug of War Begins!")
            print("-" * 50)
            print(f" | {self.draw_rope(self.position)} | ")
        velocity = 0.0
        while True:
            fatigueA = np.clip(np.exp(-self.kfA * self.timeElapsed) + np.random.normal(0, 0.08), 0.5, 1.0)
            fatigueB = np.clip(np.exp(-self.kfB * self.timeElapsed) + np.random.normal(0, 0.08), 0.5, 1.0)
            self.force_A, self.force_B = self.get_forces(fatigueA, fatigueB)
            raw_netForce = self.force_B - self.force_A
            F_drag = -self.dragCoeff * velocity * abs(velocity)
            net_force = self.apply_friction(raw_netForce) + F_drag
            acceleration = net_force / self.mass
            displacement = velocity * self.dt + 0.5 * acceleration * self.dt**2
            velocity += acceleration * self.dt
            self.position += displacement
            self.dev = self.position - self.center_index
            self.dispArr.append(displacement)
            self.devArr.append(self.dev)
            self.velArr.append(velocity)
            self.accArr.append(acceleration)
            if not self.silent:
                print(f" | {self.draw_rope(self.position)} | ")
            if self.dev >= self.winThreshold:
                self.Awin = False
                if not self.silent:
                    print("Team B wins!")
                break
            elif self.dev <= -self.winThreshold:
                self.Awin = True
                if not self.silent:
                    print("Team A wins!")
                break
            self.timeElapsed += self.dt
            self.step += 1
        if not self.silent:
            print("-" * 50+'\n')

    def save_results(self):
        row = {
            'game no.': self.gno,
            'time': self.timeElapsed,
            'winner': 'A' if self.Awin else 'B',
            'devArr': json.dumps(self.devArr),
            'dispArr': json.dumps(self.dispArr),
            'velArr': json.dumps(self.velArr),
            'accArr': json.dumps(self.accArr),
        }
        if self.file_lock is not None:
            with self.file_lock:
                results.append(row)
        else:
            results.append(row)