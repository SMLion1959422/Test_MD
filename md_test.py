import numpy as np
import math
import os
import shutil
import matplotlib.pyplot as plt
import glob as gl
from datetime import datetime

#____________________________________________________________________________________
number_of_atoms = 21         # MUST be divisible by 3 for your 3-atom molecules
Dimensions = 3
Length_of_box = 15.0         # in Angstrom
dt = 0.0001
mass = [1.0, 2.0, 3.0]       # array with each being a different atom in amu
Boundary_Conditions = 1      # 0 = periodic, 1 = reflecting
Charges = [0.41, -0.82, 0.0] # array with each being a different atom's charges
Temp = 300                   # in Kelvin
gamma = 1.0                  # Langevin friction
skip = 20
STEPS = 500 * skip

# output settings
output_mode = "folders"      # "folders" or "delete"
base_output_dir = "dumps"
#____________________________________________________________________________________

Boltzmann_Constant = 0.8314459920816467
Avogadro_Kg = 6.0221409e+26
elementary_charge = 1.60217662e-19
coulomb_constant = 8.9875517923e9 * Avogadro_Kg * elementary_charge * elementary_charge * 1e30 / 1e24

# Interaction parameters
eps = np.array([[3.24, 14.2723],
                [14.2723, 62.87]], dtype=float)     # epsilon(depth of PE well)

sig = np.array([[0.98, 2.04845],
                [2.04845, 3.1169]], dtype=float)    # sigma(distance when potential = 0)

Kr = 148000.0 / 2            # bond stiffness
bl = 0.9611                  # equilibrium bond length
Kth = 35300.0 / 2            # angle stiffness
th0 = 109.47 * np.pi / 180.0 # equilibrium bond angle converted to radians


# size of the box in x,y,z
L = np.zeros(Dimensions) + Length_of_box


#____________________________________________________________________________________
# make output folder

def setup_output_dir(base_dir, mode="folders"):
    os.makedirs(base_dir, exist_ok=True)

    if mode == "delete":
        for item in os.listdir(base_dir):
            item_path = os.path.join(base_dir, item)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.remove(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
        return base_dir

    elif mode == "folders":
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = os.path.join(base_dir, run_name)
        os.makedirs(run_dir, exist_ok=True)
        return run_dir

    else:
        raise ValueError("output_mode must be either 'folders' or 'delete'")


outdir = setup_output_dir(base_output_dir, output_mode)


#____________________________________________________________________________________
# type of atom in the molecules
# pattern is 0-1-0, repeated

type_atom = [0] * number_of_atoms
for i in range(int(number_of_atoms / 3)):
    type_atom[3 * i] = 0
    type_atom[3 * i + 1] = 1
    type_atom[3 * i + 2] = 0
type_atom = np.array(type_atom, dtype=int)


# labeling the molecules(dont want LJ/coulomb to calculate bonded atoms)
molecules = [0] * number_of_atoms
for i in range(int(number_of_atoms / 3)):
    molecules[3 * i] = i
    molecules[3 * i + 1] = i
    molecules[3 * i + 2] = i
molecules = np.array(molecules, dtype=int)


# List of 3 bonds with format: [atom_index1, atom_index2, equilibrium bond length, bond stiffness]
bnd = []
for i in range(int(number_of_atoms / 3)):
    bnd.append([3 * i, 3 * i + 1, bl, Kr])
    bnd.append([3 * i + 1, 3 * i + 2, bl, Kr])
bnd = np.array(bnd, dtype=float)


# The angles of the 3 atoms: [atom_index1, atom_index2, atom_index3, equilibrium bond angle, angle stiffness]
ang = []
for i in range(int(number_of_atoms / 3)):
    ang.append([3 * i, 3 * i + 1, 3 * i + 2, th0, Kth])
ang = np.array(ang, dtype=float)


# Array for mass and charge
mass_array = np.array([mass[type_atom[j]] for j in range(number_of_atoms)], dtype=float)
charge_array = np.array([Charges[type_atom[j]] for j in range(number_of_atoms)], dtype=float)


#____________________________________________________________________________________
# initial positions
# IMPORTANT: dont place bonded atoms randomly all over the box or forces blow up instantly

r = np.zeros((number_of_atoms, Dimensions))

for i in range(number_of_atoms // 3):
    center = np.random.rand(Dimensions) * (Length_of_box - 4.0) + 2.0

    # middle atom
    r[3 * i + 1] = center

    # put the other two atoms in a bent geometry
    dx = bl * np.sin(th0 / 2.0)
    dy = bl * np.cos(th0 / 2.0)

    r[3 * i]     = center + np.array([-dx, dy, 0.0])
    r[3 * i + 2] = center + np.array([ dx, dy, 0.0])


# small random starting velocities
v = 0.01 * (np.random.rand(number_of_atoms, Dimensions) - 0.5)


#____________________________________________________________________________________
# boundary conditions

def pbc(r):
    # wrap atoms back into box
    return np.mod(r, L)


def reflectBC(r, v):
    newr = 1.0 * r
    newv = 1.0 * v

    for i in range(number_of_atoms):
        for j in range(Dimensions):
            if newr[i][j] < 0:
                newr[i][j] = -newr[i][j]
                newv[i][j] = abs(newv[i][j])

            if newr[i][j] > L[j]:
                newr[i][j] = 2.0 * L[j] - newr[i][j]
                newv[i][j] = -abs(newv[i][j])

    return newr, newv


def minimum_image(drv):
    # for periodic boundary conditions
    return drv - L * np.round(drv / L)


#____________________________________________________________________________________
# Lennard-Jones potential for a single pair distance

def lj_potential_scalar(rij, epsij, sigij):
    r_safe = max(rij, 1e-8)
    term12 = (sigij / r_safe) ** 12
    term6 = (sigij / r_safe) ** 6
    potential = 4.0 * epsij * (term12 - term6)
    return potential


#____________________________________________________________________________________
# LJ forces

def lj_forces(r):
    F = np.zeros((number_of_atoms, Dimensions), dtype=float)

    for i in range(number_of_atoms - 1):
        for j in range(i + 1, number_of_atoms):

            # ignore atoms in same molecule
            if molecules[i] == molecules[j]:
                continue

            drv = r[j] - r[i]
            if Boundary_Conditions == 0:
                drv = minimum_image(drv)

            rij = np.linalg.norm(drv)
            if rij < 1e-12:
                continue

            ti = type_atom[i]
            tj = type_atom[j]
            epsij = eps[ti][tj]
            sigij = sig[ti][tj]

            sr6 = (sigij / rij) ** 6
            sr12 = sr6 * sr6

            # vector force
            prefactor = 24.0 * epsij * (2.0 * sr12 - sr6) / (rij * rij)
            fij = prefactor * drv

            F[i] -= fij
            F[j] += fij

    return F


#____________________________________________________________________________________
# bond length potential

def bond_potential(r, bnd):
    bond_potentials = np.zeros(number_of_atoms)

    for i in range(number_of_atoms):
        for j in range(len(bnd)):
            if int(bnd[j][0]) == i or int(bnd[j][1]) == i:
                if int(bnd[j][0]) == i:
                    ii = int(bnd[j][1])
                else:
                    ii = int(bnd[j][0])

                dr0 = bnd[j][2]
                e0 = bnd[j][3]

                drv = r[i] - r[ii]
                adr = np.linalg.norm(drv)

                BE = e0 * (adr - dr0) ** 2
                bond_potentials[i] += BE

    return bond_potentials


# gradient of bond length potential
def dBEpot(r, bnd):
    bond_forces = np.zeros((number_of_atoms, Dimensions), dtype=float)

    for j in range(len(bnd)):
        i1 = int(bnd[j][0])
        i2 = int(bnd[j][1])
        dr0 = bnd[j][2]
        e0 = bnd[j][3]

        drv = r[i1] - r[i2]
        if Boundary_Conditions == 0:
            drv = minimum_image(drv)

        adr = np.linalg.norm(drv)
        if adr < 1e-12:
            continue

        # dU/dr vector
        dBE = 2.0 * e0 * (adr - dr0) * drv / adr

        bond_forces[i1] += dBE
        bond_forces[i2] -= dBE

    return bond_forces


#____________________________________________________________________________________
# gradient of bond angle potential

def dBA(r, ang):
    angle_forces = np.zeros((number_of_atoms, Dimensions), dtype=float)

    for j in range(len(ang)):
        a1 = int(ang[j][0])
        a2 = int(ang[j][1])
        a3 = int(ang[j][2])

        th00 = ang[j][3]
        e0 = ang[j][4]

        r1 = r[a1] - r[a2]
        r2 = r[a3] - r[a2]

        if Boundary_Conditions == 0:
            r1 = minimum_image(r1)
            r2 = minimum_image(r2)

        ar1 = np.linalg.norm(r1)
        ar2 = np.linalg.norm(r2)

        if ar1 < 1e-12 or ar2 < 1e-12:
            continue

        dot = np.dot(r1, r2)
        ndot = dot / (ar1 * ar2)
        ndot = np.clip(ndot, -1.0, 1.0)

        th = math.acos(ndot)
        dUdth = -2.0 * e0 * (th - th00)

        denom = np.sqrt(max(1.0 - ndot * ndot, 1e-12))

        # atom a1
        num1 = (r2 / (ar1 * ar2)) - (dot * r1 / (ar1**3 * ar2))
        dUdr1 = dUdth * num1 / denom

        # atom a3
        num3 = (r1 / (ar1 * ar2)) - (dot * r2 / (ar2**3 * ar1))
        dUdr3 = dUdth * num3 / denom

        # center atom a2 from chain rule
        dUdr2 = -(dUdr1 + dUdr3)

        angle_forces[a1] += dUdr1
        angle_forces[a2] += dUdr2
        angle_forces[a3] += dUdr3

    return angle_forces


#____________________________________________________________________________________
# Coulomb forces

def coul_forces(r, chrgs):
    F = np.zeros((number_of_atoms, Dimensions), dtype=float)

    for i in range(number_of_atoms - 1):
        for j in range(i + 1, number_of_atoms):

            # ignore atoms in same molecule
            if molecules[i] == molecules[j]:
                continue

            drv = r[j] - r[i]
            if Boundary_Conditions == 0:
                drv = minimum_image(drv)

            rij = np.linalg.norm(drv)
            if rij < 1e-12:
                continue

            qiqj = chrgs[i] * chrgs[j]
            prefactor = coulomb_constant * qiqj / (rij ** 3)
            fij = prefactor * drv

            F[i] -= fij
            F[j] += fij

    return F


#____________________________________________________________________________________
# total deterministic force

def total_force(r):
    F = np.zeros((number_of_atoms, Dimensions), dtype=float)

    # force = -gradient(U)
    F -= dBEpot(r, bnd)
    F -= dBA(r, ang)
    F += lj_forces(r)          # this function already returns physical force
    F += coul_forces(r, charge_array)

    return F


#____________________________________________________________________________________
# temperature

def calculate_temperature(v):
    KE = 0.5 * np.sum(mass_array[:, None] * v * v)
    Temp_now = (2.0 * KE) / (3.0 * number_of_atoms * Boltzmann_Constant)
    return Temp_now


#____________________________________________________________________________________
# Langevin thermostat step
# this replaces that bad rescaleT hack

def langevin_step(r, v, dt, gamma, target_temp):
    F_curr = total_force(r)
    a_curr = F_curr / mass_array[:, None]

    # half-step velocity
    v_half = v + 0.5 * dt * a_curr

    # half-step position
    r_half = r + 0.5 * dt * v_half

    # thermostat part: friction + random noise
    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt(Boltzmann_Constant * target_temp * (1.0 - c1**2) / mass_array)
    rand = np.random.normal(0.0, 1.0, size=(number_of_atoms, Dimensions))
    v_therm = c1 * v_half + c2[:, None] * rand

    # second half-step position
    r_new = r_half + 0.5 * dt * v_therm

    # apply BCs
    if Boundary_Conditions == 0:
        r_new = pbc(r_new)
        v_mid = v_therm
    else:
        r_new, v_mid = reflectBC(r_new, v_therm)

    # force at new position
    F_new = total_force(r_new)
    a_new = F_new / mass_array[:, None]

    # second half-step velocity
    v_new = v_mid + 0.5 * dt * a_new

    return r_new, v_new


#____________________________________________________________________________________
# dump to file

def dump(r, t):
    fname = os.path.join(outdir, "t" + str(t) + ".dump")

    with open(fname, "w") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(str(t) + "\n")
        f.write("ITEM: NUMBER OF ATOMS\n")
        f.write(str(len(r)) + "\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write("0 " + str(L[0]) + "\n")
        f.write("0 " + str(L[1]) + "\n")
        f.write("0 " + str(L[2]) + "\n")
        f.write("ITEM: ATOMS id mol type x y z\n")

        for i in range(len(r)):
            f.write(
                str(i) + " " +
                str(molecules[i]) + " " +
                str(type_atom[i]) + " " +
                str(r[i][0]) + " " +
                str(r[i][1]) + " " +
                str(r[i][2]) + "\n"
            )


#____________________________________________________________________________________
# main loop

for i in range(STEPS):
    r, v = langevin_step(r, v, dt, gamma, Temp)

    if i % skip == 0:
        dump(r, int(i / skip))
        print("frame", int(i / skip), "T =", calculate_temperature(v), "->", outdir)
