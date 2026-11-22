def wheel_command(pitch_deg, pitch_rate_deg_s=0.0): # Calculate wheel torque from pitch error and pitch rate.
	pitch_gain = 0.08
	rate_gain = 0.002 # Pitch-rate gain in N m per degree/second.
	limit = 0.2

	pitch_term = pitch_gain * pitch_deg
	rate_term = pitch_rate_deg_s * rate_gain
	command = pitch_term + rate_term
	# P corrects the lean; D responds to the tipping rate.

	return max(-limit, min(limit,command)) # Clamp torque to +/-0.2 N m.

if __name__ == "__main__":
    for rate in (26.27, 0.0, -26.27):
        command = wheel_command(6.41, rate)
        print(f"Pitch rate {rate:+.2f} deg/s -> torque {command:+.3f} N·m")