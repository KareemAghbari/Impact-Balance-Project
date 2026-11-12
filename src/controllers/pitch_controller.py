def wheel_command(pitch_deg, pitch_rate_deg_s=0.0): #Defines function that takes measured pitch degree and contributes 0.02 to the command for each degree
	pitch_gain = 0.08
	rate_gain = 0.002 # Use pitch rate to add torque as the lean grows and ease off as the robot returns upright.
	limit = 0.2

	pitch_term = pitch_gain * pitch_deg
	rate_term = pitch_rate_deg_s * rate_gain
	command = pitch_term + rate_term
	# PD control uses pitch (P) to correct Sthe lean and pitch rate (D) to oppose the tipping motion.

	return max(-limit, min(limit,command)) #This limit is because motor command is limited to +0.2 (Called clamping)

if __name__ == "__main__":
    for rate in (26.27, 0.0, -26.27):
        command = wheel_command(6.41, rate)
        print(f"Pitch rate {rate:+.2f} deg/s -> torque {command:+.3f} N·m")