import numpy as np
import math
import os
import shutil
import matplotlib.pyplot as plt
import glob as gl
from datetime import datetime

# ____________________________________________________________________________________
number_of_atoms = 21
Dimensions = 3
Length_of_box = 20.0          # in Angstrom
dt = 0.0001                   # in ps
Boundary_Conditions = 1       # 0 for periodic, 1 for reflecting
mass = [1.0, 16.0]            # masses of particle types in Daltons
Charges = [0.41, -0.82]       # charges of particle types
Temp = 300
gamma = 1.0                   # Langevin friction

# OUTPUT SETTINGS
output_mode = "folders"       # "folders" = make a new folder each run
                              # "delete"  = delete old files in dumps/ before running
base_output_dir = "dumps"
# ____________________________________________________________________________________

Boltzmann_Constant = 0.8314459920816467
Avogadro_Kg = 6.0221409e+26
elementary_charge = 1.60217662e-19
coulomb_constant = 8.9875517923e9 * Avogadro_Kg * 1e30 * elementary_charge * elementary_charge / 1e24

# Interaction parameters
eps = [[3.24, 14.2723], [14.2723, 62.87]]
sig = [[0.98, 2.04845], [2.04845, 3.1169]]
Kr = 148000.0 / 2
bl = 0.9611
Kth = 35300.0 / 2
th0 = 109.47 * np.pi / 180.0

# Set dimensions of box
L = np.zeros([Dimensions]) + Length_of_box

# Arrays of variables
r = np.random.rand(number_of_atoms, Dimensions) * Length_of_box
v = np.random.rand(number_of_atoms, Dimensions) - 0.5

# Used GPT for output directory function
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

# List of bonds: [atom1, atom2, equilibrium bond length, bond stiffness]
bnd = []
for i in range(int(number_of_atoms / 3)):
    bnd.append([3 * i, 3 * i + 1, bl, Kr])
    bnd.append([3 * i + 1, 3 * i + 2, bl, Kr])
bnd = np.array(bnd)

# List of angles: [atom1, atom2, atom3, equilibrium angle, angle stiffness]
ang = []
for i in range(int(number_of_atoms / 3)):
    ang.append([3 * i, 3 * i + 1, 3 * i + 2, th0, Kth])
ang = np.array(ang)

# Type of atom in groups of 3
type_atom = [0] * number_of_atoms
for i in range(int(number_of_atoms / 3)):
    type_atom[3 * i] = 0
    type_atom[3 * i + 1] = 1
    type_atom[3 * i + 2] = 0

# Label molecules
molecules = [0] * number_of_atoms
for i in range(int(number_of_atoms / 3)):
    molecules[3 * i] = i
    molecules[3 * i + 1] = i
    molecules[3 * i + 2] = i

# Mass and charge arrays
mass_array = np.array([mass[type_atom[j]] for j in range(number_of_atoms)])
charge_array = np.array([Charges[type_atom[j]] for j in range(number_of_atoms)])


# Reflecting boundary conditions
def reflectBC(r, v):
    newv = 1.0 * v
    newr = 1.0 * r
    for i in range(number_of_atoms):
        for j in range(Dimensions):
            if newr[i][j] < 0:
                newr[i][j] = -newr[i][j]
                newv[i][j] = abs(v[i][j])
            if newr[i][j] > L[j]:
                newr[i][j] = 2.0 * L[j] - newr[i][j]
                newv[i][j] = -abs(v[i][j])
    return newr, newv


# Lennard-Jones potential
def lj_potential(r, i, sigg, epss):
    sg = np.delete(np.array([sigg[type_atom[j]] for j in range(number_of_atoms)]), i)
    ep = np.delete(np.array([epss[type_atom[j]] for j in range(number_of_atoms)]), i)

    for ii in range(number_of_atoms):
        if molecules[i] == molecules[ii]:
            ep[ii] = 0

    drv = r - r[i]
    drv = np.delete(drv, i, 0)
    dr = [np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) for a in drv]

    r6 = (sg / np.array(dr)) ** 6
    r12 = (sg / np.array(dr)) ** 12
    LJP = 4.0 * eps * sum(ep * r6 - ep * r12)
    return LJP


# Force for Lennard-Jones potential
def dLJp(r, i, sigl, epsl, bnd):
    sg = np.delete(np.array([sigl[type_atom[j]] for j in range(number_of_atoms)]), i)
    ep = np.array([epsl[type_atom[j]] for j in range(number_of_atoms)])

    for ii in range(number_of_atoms):
        if molecules[i] == molecules[ii]:
            ep[ii] = 0

    ep = np.delete(ep, i)
    drv = r - r[i]
    drv = np.delete(drv, i, 0)
    dr = [np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) for a in drv]

    r8 = ep * (sg ** 6) * (1.0 / np.array(dr)) ** 8
    r14 = 2.0 * ep * (sg ** 12) * (1.0 / np.array(dr)) ** 14
    r8v = np.transpose(np.transpose(drv) * r8)
    r14v = np.transpose(np.transpose(drv) * r14)
    r8vs = np.sum(r8v, axis=0)
    r14vs = np.sum(r14v, axis=0)
    dLJP = 24.0 * (r14vs - r8vs)
    return dLJP


# Bond length potential
def bond_potential(r, bnd):
    bond_potentials = np.zeros(number_of_atoms)
    for i in range(number_of_atoms):
        for j in range(len(bnd)):
            if bnd[j][0] == i or bnd[j][1] == i:
                if bnd[j][0] == i:
                    ii = int(bnd[j][1])
                else:
                    ii = int(bnd[j][0])

                dr0 = bnd[j][2]
                e0 = bnd[j][3]
                drv = r[i] - r[ii]
                drv2 = drv * drv
                adr2 = sum(drv2)
                adr = np.sqrt(adr2)
                BE = e0 * (adr - dr0) ** 2
                bond_potentials[i] += BE
    return bond_potentials


# Force for bond length potential
def dBEpot(r, bnd):
    bond_forces = np.zeros([number_of_atoms, 3])
    for i in range(number_of_atoms):
        for j in range(len(bnd)):
            if bnd[j][0] == i or bnd[j][1] == i:
                if bnd[j][0] == i:
                    ii = int(bnd[j][1])
                else:
                    ii = int(bnd[j][0])

                dr0 = bnd[j][2]
                e0 = bnd[j][3]
                drv = r[i] - r[ii]
                drv2 = drv * drv
                adr2 = sum(drv2)
                adr = np.sqrt(adr2)
                dBE = 2.0 * e0 * (adr - dr0) * drv / adr
                bond_forces[i] += dBE
    return bond_forces


# Gradient of bond angle potential
def dBA(r, ang):
    angle_forces = np.zeros([number_of_atoms, 3])
    for i in range(number_of_atoms):
        for j in range(len(ang)):
            a1 = int(ang[j][0])
            a2 = int(ang[j][1])
            a3 = int(ang[j][2])

            if i == a1 or i == a2 or i == a3:
                th00 = ang[j][3]
                e0 = ang[j][4]

                if i == a1 or i == a2:
                    r1 = r[a1] - r[a2]
                    r2 = r[a3] - r[a2]
                else:
                    r1 = r[a3] - r[a2]
                    r2 = r[a1] - r[a2]

                ar1 = np.sqrt(sum(r1 * r1))
                ar2 = np.sqrt(sum(r2 * r2))
                dot = sum(r1 * r2)
                ndot = dot / (ar1 * ar2)
                ndot = np.clip(ndot, -1.0, 1.0)
                th = math.acos(ndot)
                dUdth = -2.0 * e0 * (th - th00)

                denominator = np.sqrt(max(1.0 - ndot * ndot, 1e-12))

                if a1 == i or a3 == i:
                    numerator = (r2 / (ar1 * ar2)) - (dot * r1 / (ar1**3 * ar2))
                    dUdr = dUdth * numerator / denominator
                    angle_forces[i] += dUdr

                if i == a2:
                    n1 = -(r2 + r1)
                    n2 = dot * r1 / (ar1 * ar1)
                    n3 = dot * r2 / (ar2 * ar2)
                    numerator = (n1 - n2 + n3) / (ar1 * ar2)
                    dUdr = dUdth * numerator / denominator
                    angle_forces[i] += dUdr
    return angle_forces


# Derivative of Coulomb potential
def coul(r, i, chrgs):
    q0 = chrgs[i]
    qs = 1.0 * np.array(chrgs)

    for j in range(number_of_atoms):
        if molecules[i] == molecules[j]:
            qs[j] = 0.0

    qs = np.delete(qs, i)
    drv = r - r[i]
    drv = np.delete(drv, i, 0)
    dr = [np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) for a in drv]

    r3 = q0 * qs * coulomb_constant * ((1.0 / np.array(dr)) ** 3.0)
    FF = np.transpose(np.transpose(drv) * r3)
    Fs = np.sum(FF, axis=0)
    return Fs


# Total deterministic force
def total_force(r, sigg, epss):
    F = -np.array([dLJp(r, i, sigg[type_atom[i]], epss[type_atom[i]], bnd) for i in range(number_of_atoms)])
    F = F - dBEpot(r, bnd)
    F = F - dBA(r, ang)
    F = F - np.array([coul(r, i, charge_array) for i in range(number_of_atoms)])
    return F


# Langevin thermostat integrator step
def langevin_step(r, v, dt, gamma, target_temp, sigg, epss):
    F_curr = total_force(r, sigg, epss)
    a_curr = F_curr / mass_array[:, None]

    v_half = v + 0.5 * dt * a_curr
    r_half = r + 0.5 * dt * v_half

    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt(Boltzmann_Constant * target_temp * (1.0 - c1**2) / mass_array)
    random_kick = np.random.normal(0.0, 1.0, size=(number_of_atoms, Dimensions))
    v_therm = c1 * v_half + c2[:, None] * random_kick

    r_new = r_half + 0.5 * dt * v_therm

    if Boundary_Conditions == 0:
        r_new = r_new % L
        v_mid = v_therm
    elif Boundary_Conditions == 1:
        r_new, v_mid = reflectBC(r_new, v_therm)
    else:
        v_mid = v_therm

    F_new = total_force(r_new, sigg, epss)
    a_new = F_new / mass_array[:, None]
    v_new = v_mid + 0.5 * dt * a_new

    return r_new, v_new


def calculate_temperature(v):
    KE = 0.5 * np.sum(mass_array[:, None] * v * v)
    Temp_now = (2.0 * KE) / (3.0 * number_of_atoms * Boltzmann_Constant)
    return Temp_now


# Dump to file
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
                str(i) + " " + str(molecules[i]) + " " + str(type_atom[i]) + " " +
                str(r[i][0]) + " " + str(r[i][1]) + " " + str(r[i][2]) + "\n"
            )


skip = 10
STEPS = 500 * skip

for i in range(STEPS):
    r, v = langevin_step(r, v, dt, gamma, Temp, sig, eps)

    if i % skip == 0:
        dump(r, int(i / skip))
        print(int(i / skip), "T =", calculate_temperature(v), "->", outdir)
