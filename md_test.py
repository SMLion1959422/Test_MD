import numpy as np 
import math
import os
import matplotlib.pyplot as plt
import glob as gl

#____________________________________________________________________________________
number_of_atoms = 20
Dimensions = 3
Length_of_box = 15          #in Angstrom
dt = 0.0001
mass = [1,2,3]              #array with each being a different atom in amu
Boundary_Conditions = 1
Charges = []                #array with each being a different atom's charges
Temp = 300                  #in Kelvin 
skip = 20
STEPS = 50*skip
#____________________________________________________________________________________
Boltzmann_Constant = 0.8314459920816467 
Avogadro_Kg = 6.0221409e+26
elementary_charge = 1.60217662e-19  #constant will be used in q=ne; this is just to find charge 
coulomb_constant = 8.9875517923e9*Avogadro_Kg*elementary_charge*elementary_charge* 1e30 / 1e24

# Interaction parameters
eps = [[3.24, 14.2723], [14.2723, 62.87]] #epsilon(depth of PE well) is dependent on the atom 
sig = [[0.98, 2.04845], [2.04845, 3.1169]]  #sigma(distance when potential =0) Dependent on the atom 
Kr = 148000.0 / 2 #find stiffness of bond(units are kcal/mol/A^2)-pretty much like spring constant 
bl = 0.9611 #equilibrium bond length(look the the well)
Kth = 35300.0 / 2    #the angle stiffness(another constant)
th0 = 109.47 * np.pi / 180.0     #equilibrium bond angle converted to radians 


L = np.zeros([D]) + Length_of_box #size of the box 
#remember that np.random gives numbers between 0 and 1
#we dont want system to linearly move to one side so 0.5 will be center and velocity can randomly go left and right 
r = np.random.rand(number_of_atoms, Dimensions) * Length_of_box  #just used random starting position
v = np.mean(np.random.rand(number_of_atoms, Dimensions)) -0.5  #random and centered velocity so it is either left or right 

#List of 3 bonds with format: [atom_index1, atom_index2, equillbirum bond length, bond stiffness]
bnd= []
for i in range(int(number_of_atoms/3)):
    bnd.append([3*i, 3*i+1,bl,Kr])
    bnd.append([3*i+1, 3*i+2, bl, Kr])
#turn into array
bnd = np.array(bnd)

#The angles of the 3 atoms: [atom_index1, atom_index2, atom_index3, equilibrium bond angle, angle stiffness]
ang = []
for i in range(int(number_of_atoms/3)):
    ang.append([3*i, 3*i+1, 3*i+2, th0, Kth])
ang = np.array(ang)

#Type of atom in the bonds
type_atom = [0] * number_of_atoms
for i in range([int(number_of_atoms/3)]):
    type_atom[3*i] = 0
    type_atom[3*i+1] = 1
    type_atom[3*i+2] = 0

#Labeling the molecules(dont want LJ to calculate bonded atoms) so im just going to use loop
molecules=[0]*number_of_atoms
for i in range(int(number_of_atoms/3)):
    molecules[3*i]=i
    molecules[3*i+1]=i
    molecules[3*i+2]=i

#Array for mass and charge
mass_array = np.array([mass[type_atom[j]] for j in range(number_of_atoms)])
charge_arrary = np.array([Charges[type[j]] for j in range(number_of_atoms)])

#the PBC is what ill use
def pbc(r):
    for i in range(number_of_atoms):        
        for j in range(Dimensions):    # x, y, z
            if r[i][j] < 0:
                r[i][j] += L[j]

            if r[i][j] > L[j]:
                r[i][j] -= L[j]

    return r

#Lennard-Jones potential
def lj_potential(r, i, eps, sig):
    # Ensure r is not zero or too small to avoid division by zero/overflow
    # For r values very close to 0, the potential should be very large (repulsive)
    # We'll handle this by clipping r or returning a large value for r < some_threshold * sigma
    # For plotting, it's often fine to start r from a small positive value.
    # For actual simulation, very small r would lead to huge forces.

    # Create a safe version of r to avoid division by zero or very small numbers
    # For r values smaller than a fraction of sigma (e.g., 0.5*sigma), the potential is extremely repulsive.
    # We can cap the potential or filter r for plotting.
    r_safe = np.maximum(r, 0.001) # Prevent r=0, use a small floor

    term12 = (sig / r_safe)**12
    term6 = (sig / r_safe)**6
    potential = 4 * eps* (term12 - term6)
    return potential

