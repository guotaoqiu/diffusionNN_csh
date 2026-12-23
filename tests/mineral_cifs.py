"""Crystal structures used by tests/test_minerals.py, as CIF text.

JENNITE and TOBERMORITE_14 are the entries 9012921 and 9013974 of the Crystallography Open Database
(http://www.crystallography.net), which took them from the American Mineralogist Crystal Structure Database
(entries 0012177 and 0014073). The structures were published by E. Bonaccorsi, S. Merlino and H. F. W. Taylor,
Cement and Concrete Research 34 (2004) 1481-1488 (jennite), and by E. Bonaccorsi, S. Merlino and co-workers,
Journal of the American Ceramic Society 88 (2005) 505-512 (tobermorite 14 A). Header comments and a few items
that the tests do not read were left out; the cells, symmetry operations and sites are unchanged.
PORTLANDITE_* are written by hand from the textbook structure (P-3m1, a = 3.589, c = 4.911 A, O at z = 0.2341,
H at z = 0.4248) in three forms: with the column of attached hydrogens, with an H site, and with neither.
SPLIT is an invented cell with a half-occupied site next to a centre of symmetry.
"""

JENNITE = """\
data_9012921
loop_
_publ_author_name
'Bonaccorsi, E.'
'Merlino, S.'
'Taylor, H. F. W.'
_publ_section_title
;
 The crystal structure of jennite, Ca9Si6O18(OH)6*8H2O
;
_journal_name_full               'Cement and Concrete Research'
_journal_page_first              1481
_journal_volume                  34
_journal_year                    2004
_chemical_formula_sum            'Ca9 H22 O32 Si6'
_chemical_name_mineral           Jennite
_symmetry_space_group_name_H-M   'P -1'
_cell_angle_alpha                101.30
_cell_angle_beta                 96.98
_cell_angle_gamma                109.65
_cell_length_a                   10.576
_cell_length_b                   7.265
_cell_length_c                   10.931
loop_
_space_group_symop_operation_xyz
x,y,z
-x,-y,-z
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
_atom_site_type_symbol
_atom_site_attached_hydrogens
Ca1 0.06010 0.36320 0.36480 0.05900 Ca 0
Ca2 0.42260 0.79840 0.36170 0.05600 Ca 0
Ca3 0.06580 0.86640 0.37690 0.06100 Ca 0
Ca4 0.42890 0.29540 0.35310 0.06100 Ca 0
Ca5 0.00000 0.50000 0.00000 0.07200 Ca 0
Si1 0.80140 0.94200 0.19390 0.06000 Si 0
Si2 0.72480 0.24100 0.37480 0.06300 Si 0
Si3 0.72220 0.67300 0.37840 0.05800 Si 0
O1 0.97000 0.02400 0.24600 0.05100 O 0
O-H2 0.27300 0.96200 0.30800 0.06900 O 1
O3 0.58800 0.12900 0.42300 0.04700 O 0
O4 0.87200 0.31800 0.48700 0.05700 O 0
O5 0.74200 0.12100 0.24600 0.06800 O 0
O6 0.72000 0.74700 0.24900 0.06000 O 0
O7 0.70100 0.43300 0.33100 0.07100 O 0
O8 0.75600 0.85900 0.04090 0.04700 O 0
O9 0.58100 0.65800 0.42900 0.05500 O 0
O10 0.86600 0.79400 0.48000 0.05800 O 0
O-H11 0.27300 0.45800 0.30300 0.06600 O 1
O-H12 0.98500 0.54200 0.23000 0.06500 O 1
Wat13 0.44300 0.19300 0.12900 0.08600 O 2
Wat14 0.54200 0.19100 0.86300 0.08000 O 2
Wat1 0.91400 0.14300 0.94100 0.07900 O 2
Wat2 0.78100 0.51900 0.96400 0.08300 O 2
"""

TOBERMORITE_14 = """\
data_9013974
loop_
_publ_author_name
'Bonaccorsi, E.'
'Merlino, S.'
_publ_section_title
;
 The crystal of tobermorite 14 A (plombierite) a C-S-H phase
;
_journal_name_full               'Journal of the American Ceramic Society'
_journal_page_first              505
_journal_volume                  88
_journal_year                    2005
_chemical_formula_sum            'Ca2.5 H11 O12.5 Si3'
_chemical_name_mineral           Plombierite
_symmetry_space_group_name_H-M   'B 1 1 b'
_cell_angle_alpha                90
_cell_angle_beta                 90
_cell_angle_gamma                123.25
_cell_length_a                   6.735
_cell_length_b                   7.425
_cell_length_c                   27.987
loop_
_space_group_symop_operation_xyz
x,y,z
1/2+x,y,1/2+z
x,1/2+y,-z
1/2+x,1/2+y,1/2-z
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
_atom_site_type_symbol
_atom_site_attached_hydrogens
Cal 0.73700 0.42500 0.28520 1.00000 0.02900 Ca 0
Ca3 0.25100 0.42800 0.21470 1.00000 0.02900 Ca 0
Sil 0.75000 0.38600 0.17520 1.00000 0.03600 Si 0
Si2 0.89500 0.75000 0.10410 1.00000 0.04600 Si 0
Si3 0.74300 0.96100 0.17510 1.00000 0.03000 Si 0
O1 0.75200 0.51200 0.12480 1.00000 0.03100 O 0
O2 0.76000 0.18900 0.15420 1.00000 0.04200 O 0
O3 0.97200 0.55400 0.20700 1.00000 0.02400 O 0
O4 0.51800 0.30100 0.20650 1.00000 0.01900 O 0
O5 0.88700 0.25000 -0.04820 1.00000 0.08100 O 0
O-H6 0.18200 0.88800 0.11750 1.00000 0.06200 O 1
Wat6 0.29200 0.44500 0.12960 1.00000 0.05100 O 2
O7 0.75900 0.86000 0.12520 1.00000 0.05100 O 0
O8 0.50100 0.82400 0.20670 1.00000 0.01900 O 0
O9 0.98200 0.03300 0.20690 1.00000 0.05200 O 0
Wat1 -0.05000 0.76900 -0.05600 1.00000 0.10000 O 2
Wat2 0.46100 0.78700 -0.00300 0.50000 0.07000 O 2
Wat3 0.29700 0.21200 0.00300 0.50000 0.08000 O 2
Ca2 0.87900 0.99400 0.00190 0.50000 0.07000 Ca 0
Wat4 0.73300 0.42900 0.00000 0.50000 0.07000 O 2
"""

_PORTLANDITE_HEAD = """\
data_portlandite
_chemical_name_mineral Portlandite
_symmetry_space_group_name_H-M 'P -3 m 1'
_cell_length_a 3.589
_cell_length_b 3.589
_cell_length_c 4.911
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
loop_
_space_group_symop_operation_xyz
'x,y,z'
'x-y,-y,-z'
'-x,-x+y,-z'
'y,x,-z'
'-y,-x,z'
'-x,-y,-z'
'-x+y,y,z'
'x,x-y,z'
'-y,x-y,z'
'-x+y,-x,z'
'y,-x+y,-z'
'x-y,x,-z'
"""

PORTLANDITE_COLUMN = _PORTLANDITE_HEAD + """\
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_type_symbol
_atom_site_attached_hydrogens
Ca1 0.00000 0.00000 0.00000 Ca 0
O-H1 0.33333 0.66667 0.23410 O 1
"""

PORTLANDITE_H = _PORTLANDITE_HEAD + """\
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Ca 0.00000 0.00000 0.00000 1.0
O 0.33333 0.66667 0.23410 1.0
H 0.33333 0.66667 0.42480 1.0
"""

PORTLANDITE_BARE = _PORTLANDITE_HEAD + """\
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ca 0.00000 0.00000 0.00000
O 0.33333 0.66667 0.23410
"""

SPLIT = """\
data_split
_symmetry_space_group_name_H-M 'P -1'
_cell_length_a 10.0
_cell_length_b 11.0
_cell_length_c 12.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
-x,-y,-z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Ca1 Ca2+ 0.46 0.50 0.50 0.5
O1 O2- 0.20 0.20 0.20 0.5
Si1 Si4+ 0.00 0.00 0.00 1.0
"""
