import math

current_mass = 11.0
deltav = [2.5,3.1,3.5]
for i in range(0,len(deltav)):
    ve = 2794.9
    current_mass = current_mass / (math.e ** (deltav[i] / ve))
    print(current_mass)