#!/usr/bin/env python3
"""Test all qeschema PwDocument methods on MoS2.xml"""

import qeschema

# Read the XML file with validation disabled
pw_doc = qeschema.PwDocument()
pw_doc.read('.ref/MoS2.xml', validation='skip')

# Test each getter method
print("=== get_total_energy ===")
print(pw_doc.get_total_energy())

print("\n=== get_atomic_positions ===")
print(pw_doc.get_atomic_positions())

print("\n=== get_cell_parameters ===")
print(pw_doc.get_cell_parameters())

print("\n=== get_forces ===")
print(pw_doc.get_forces())

print("\n=== get_stress ===")
print(pw_doc.get_stress())

print("\n=== get_k_points ===")
print(pw_doc.get_k_points())

print("\n=== get_ks_eigenvalues ===")
print(pw_doc.get_ks_eigenvalues())

print("\n=== get_fortran_input (first 500 chars) ===")
print("Skipped - validation error with twoch_ element in input")