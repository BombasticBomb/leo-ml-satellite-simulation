def calc(t,y):
	output = 2 * t
	return output

t_i = 0.0
y_i = 0.0
h = 0.1

#RK4 Code
def rk4(t_i, y_i, h):
	rk1 = h * calc(t_i, y_i)
	rk2 = h * calc(t_i + (0.5*h), y_i + (0.5*rk1))
	rk3 = h * calc(t_i + (0.5*h), y_i + (0.5*rk2))
	rk4 = h * calc(t_i + h, y_i + rk3)
	return y_i + ((1/6)*(rk1+2*rk2+2*rk3+rk4))

for i in range(0, 1000):
	output = rk4(t_i, y_i, h)
	print(output) 
	t_i += h
	y_i = output

def atmospheric_drag(r_sat, v_sat, dt, dragCoeff, A, m, calculate):
  global saved_density
  f107 = 140
  f107a = 140
  ap = 15

  # Convert to Geodetic
  lat, long, alt = pm.eci2geodetic(
      r_sat[0] * 1000, r_sat[1] * 1000, r_sat[2] * 1000, dt
  )

  # Format inputs for pymsis (altitude in km)
  dates = np.array([dt], dtype="datetime64[s]")
  aps = np.array([[ap] * 7])

  # Calculate atmospheric density
  if calculate == True:
    density = pymsis.calculate(
        dates,
        long,
        lat,
        (alt / 1000),  # In km
        f107s=f107,
        f107as=f107a,
        aps=aps,
    )
    density = float(density.ravel()[0])  # Take only atmospheric density
    saved_density = density
  else:
    density = saved_density

  # Calculate relative velocity for drag equation
  v_rel_atm = v_sat - np.cross(omega_earth, r_sat)
  drag = (
      -0.5
      * density
      * dragCoeff
      * (A / m)
      * (np.linalg.norm(v_rel_atm) * 1000)
      * (v_rel_atm * 1000)
  )
  return drag / 1000.0


# Add SRP after done
def compute_total_acceleration(r_sat, v_sat, date, calculate):
  a_2b = twoBody(r_sat)
  a_j2 = j2(r_sat, date)
  a_drag = atmospheric_drag(
      r_sat, v_sat, date, 2.2, 0.055, 12, calculate
  )  # Tune later
  return a_2b + a_j2 + a_drag
