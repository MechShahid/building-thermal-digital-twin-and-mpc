class ThermostatController:

    def __init__(
        self,
        T_set=21.0,
        deadband=1.0,
        Q_max=5000.0,
    ):

        self.T_lower = T_set - deadband / 2.0
        self.T_upper = T_set + deadband / 2.0

        self.Q_max = Q_max
        self.is_on = False

    def control(self, T_indoor):

        if T_indoor <= self.T_lower:

            self.is_on = True

        elif T_indoor >= self.T_upper:

            self.is_on = False

        if self.is_on:

            return self.Q_max

        return 0.0
