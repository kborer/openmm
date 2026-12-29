import unittest
import os
import tempfile
from validateConstraints import *
from openmm.app import *
from openmm import *
from openmm.unit import *
import openmm.app.element as elem
from openmm.app.internal.amber_file_parser import PrmtopLoader

inpcrd1 = AmberInpcrdFile('systems/alanine-dipeptide-explicit.inpcrd')
inpcrd3 = AmberInpcrdFile('systems/ff14ipq.rst7')
inpcrd4 = AmberInpcrdFile('systems/Mg_water.inpcrd')
inpcrd7 = AmberInpcrdFile('systems/18protein.rst7')
prmtop1 = AmberPrmtopFile('systems/alanine-dipeptide-explicit.prmtop')
prmtop2 = AmberPrmtopFile('systems/alanine-dipeptide-implicit.prmtop')
prmtop3 = AmberPrmtopFile('systems/ff14ipq.parm7', periodicBoxVectors=inpcrd3.boxVectors)
prmtop4 = AmberPrmtopFile('systems/Mg_water.prmtop', periodicBoxVectors=inpcrd4.boxVectors)
prmtop5 = AmberPrmtopFile('systems/tz2.truncoct.parm7')
prmtop6 = AmberPrmtopFile('systems/gaffwat.parm7')
prmtop7 = AmberPrmtopFile('systems/18protein.parm7', periodicBoxVectors=inpcrd7.boxVectors)

class TestAmberPrmtopFile(unittest.TestCase):

    """Test the AmberPrmtopFile.createSystem() method."""

    def test_NonbondedMethod(self):
        """Test all six options for the nonbondedMethod parameter."""

        methodMap = {NoCutoff:NonbondedForce.NoCutoff,
                     CutoffNonPeriodic:NonbondedForce.CutoffNonPeriodic,
                     CutoffPeriodic:NonbondedForce.CutoffPeriodic,
                     Ewald:NonbondedForce.Ewald,
                     PME:NonbondedForce.PME,
                     LJPME:NonbondedForce.LJPME}
        for method in methodMap:
            system = prmtop1.createSystem(nonbondedMethod=method)
            forces = system.getForces()
            self.assertTrue(any(isinstance(f, NonbondedForce) and
                                f.getNonbondedMethod()==methodMap[method]
                                for f in forces))

    def test_LJPME_NBFIX(self):
        """Test LJPME with NBFIX."""

        with self.assertRaisesRegex(ValueError, 'LJPME is not supported'):
            prmtop3.createSystem(nonbondedMethod=LJPME)

    def test_Cutoff(self):
        """Test to make sure the nonbondedCutoff parameter is passed correctly."""

        for method in [CutoffNonPeriodic, CutoffPeriodic, Ewald, PME, LJPME]:
            system = prmtop1.createSystem(nonbondedMethod=method,
                                          nonbondedCutoff=2*nanometer,
                                          constraints=HBonds)
            cutoff_distance = 0.0*nanometer
            cutoff_check = 2.0*nanometer
            for force in system.getForces():
                if isinstance(force, NonbondedForce):
                    cutoff_distance = force.getCutoffDistance()
            self.assertEqual(cutoff_distance, cutoff_check)

    def test_EwaldErrorTolerance(self):
        """Test to make sure the ewaldErrorTolerance parameter is passed correctly."""

        for method in [Ewald, PME, LJPME]:
            system = prmtop1.createSystem(nonbondedMethod=method,
                                          ewaldErrorTolerance=1e-6,
                                          constraints=HBonds)
            tolerance = 0
            tolerance_check = 1e-6
            for force in system.getForces():
                if isinstance(force, NonbondedForce):
                    tolerance = force.getEwaldErrorTolerance()
            self.assertEqual(tolerance, tolerance_check)

    def test_RemoveCMMotion(self):
        """Test both options (True and False) for the removeCMMotion parameter."""

        for b in [True, False]:
            system = prmtop1.createSystem(removeCMMotion=b)
            forces = system.getForces()
            self.assertEqual(any(isinstance(f, CMMotionRemover) for f in forces), b)

    def test_RigidWaterAndConstraints(self):
        """Test all eight options for the constraints and rigidWater parameters."""

        topology = prmtop1.topology
        for constraints in [None, HBonds, AllBonds, HAngles]:
            for rigidWater in [True, False]:
                system = prmtop1.createSystem(constraints=constraints, rigidWater=rigidWater)
                if constraints != None:
                    # Amber adds an extra "bond" between water hydrogens, so any constraint
                    # method except None is equivalent to rigidWater=True.
                    rigidWater = True
                validateConstraints(self, topology, system, constraints, rigidWater)

    def test_ImplicitSolvent(self):
        """Test the four types of implicit solvents using the implicitSolvent
        parameter.

        """
        for implicitSolvent_value, gbsa in zip([HCT, OBC1, OBC2, GBn], ['ACE', None, 'ACE', None]):
            system = prmtop2.createSystem(implicitSolvent=implicitSolvent_value, sasaMethod=gbsa)
            forces = system.getForces()
            if implicitSolvent_value in set([HCT, OBC1, GBn]):
                force_type = CustomGBForce
            else:
                force_type = GBSAOBCForce

            self.assertTrue(any(isinstance(f, force_type) for f in forces))

    def test_ImplicitSolventParameters(self):
        """Test that parameters are set correctly for the different types of implicit solvent."""
        methodMap = {NoCutoff:NonbondedForce.NoCutoff,
                     CutoffNonPeriodic:NonbondedForce.CutoffNonPeriodic}
        for implicitSolvent_value in [HCT, OBC1, OBC2, GBn]:
            for method in methodMap:
                system = prmtop2.createSystem(implicitSolvent=implicitSolvent_value,
                                    solventDielectric=50.0, soluteDielectric=0.9, nonbondedMethod=method)
                if implicitSolvent_value in set([HCT, OBC1, GBn]):
                    for force in system.getForces():
                        if isinstance(force, CustomGBForce):
                            self.assertEqual(force.getNonbondedMethod(), methodMap[method])
                        if isinstance(force, NonbondedForce):
                            self.assertEqual(force.getReactionFieldDielectric(), 1.0)
                            self.assertEqual(force.getNonbondedMethod(), methodMap[method])
                else:
                    for force in system.getForces():
                        if isinstance(force, GBSAOBCForce):
                            self.assertEqual(force.getNonbondedMethod(), methodMap[method])
                            if force.getSolventDielectric() == 50.0:
                                found_matching_solvent_dielectric = True
                            if force.getSoluteDielectric() == 0.9:
                                found_matching_solute_dielectric = True
                        if isinstance(force, NonbondedForce):
                            self.assertEqual(force.getReactionFieldDielectric(), 1.0)
                            self.assertEqual(force.getNonbondedMethod(), methodMap[method])
                    self.assertTrue(found_matching_solvent_dielectric and
                                    found_matching_solute_dielectric)

    def test_ImplicitSolventZeroSA(self):
        """Test that requesting sasaMethod=None yields a surface area energy of 0 when
           prmtop.createSystem produces a GBSAOBCForce"""
        system = prmtop2.createSystem(implicitSolvent=OBC2, sasaMethod=None)
        for force in system.getForces():
            if isinstance(force, GBSAOBCForce):
                self.assertEqual(force.getSurfaceAreaEnergy(), 0*kilojoule/(nanometer**2*mole))

    def test_SASAMethodAlias(self):
        """Tests that gbsaModel is an alias for sasaMethod"""
        for method in (None, 'ACE', 'LCPO'):
            system1 = prmtop2.createSystem(implicitSolvent=OBC2, sasaMethod=method)
            system2 = prmtop2.createSystem(implicitSolvent=OBC2, gbsaModel=method)
            self.assertEqual(XmlSerializer.serialize(system1), XmlSerializer.serialize(system2))

    def test_SASAMethodDefault(self):
        """Tests that ACE is the default for sasaMethod"""
        system1 = prmtop2.createSystem(implicitSolvent=OBC2)
        system2 = prmtop2.createSystem(implicitSolvent=OBC2, sasaMethod='ACE')
        self.assertEqual(XmlSerializer.serialize(system1), XmlSerializer.serialize(system2))

    def test_HydrogenMass(self):
        """Test that altering the mass of hydrogens works correctly."""

        topology = prmtop1.topology
        hydrogenMass = 4*amu
        system1 = prmtop1.createSystem()
        system2 = prmtop1.createSystem(hydrogenMass=hydrogenMass)
        for atom in topology.atoms():
            if atom.element == elem.hydrogen:
                self.assertNotEqual(hydrogenMass, system1.getParticleMass(atom.index))
                if atom.residue.name == 'HOH':
                    self.assertEqual(system1.getParticleMass(atom.index), system2.getParticleMass(atom.index))
                else:
                    self.assertEqual(hydrogenMass, system2.getParticleMass(atom.index))
        totalMass1 = sum([system1.getParticleMass(i) for i in range(system1.getNumParticles())]).value_in_unit(amu)
        totalMass2 = sum([system2.getParticleMass(i) for i in range(system2.getNumParticles())]).value_in_unit(amu)
        self.assertAlmostEqual(totalMass1, totalMass2)

    def test_NBFIX_LongRange(self):
        """Test prmtop files with NBFIX LJ modifications w/ long-range correction"""
        system = prmtop3.createSystem(nonbondedMethod=PME,
                                      nonbondedCutoff=8*angstroms)
        # Check the forces
        has_nonbond_force = has_custom_nonbond_force = False
        nonbond_exceptions = custom_nonbond_exclusions = 0
        for force in system.getForces():
            if isinstance(force, NonbondedForce):
                has_nonbond_force = True
                nonbond_exceptions = force.getNumExceptions()
            elif isinstance(force, CustomNonbondedForce):
                has_custom_nonbond_force = True
                custom_nonbond_exceptions = force.getNumExclusions()
        self.assertTrue(has_nonbond_force)
        self.assertTrue(has_custom_nonbond_force)
        self.assertEqual(nonbond_exceptions, custom_nonbond_exceptions)
        integrator = VerletIntegrator(1.0*femtoseconds)
        # Use reference platform, since it should always be present and
        # 'working', and the system is plenty small so this won't be too slow
        sim = Simulation(prmtop3.topology, system, integrator, Platform.getPlatform('Reference'))
        # Check that the energy is about what we expect it to be
        sim.context.setPositions(inpcrd3.positions)
        ene = sim.context.getState(getEnergy=True, enforcePeriodicBox=True).getPotentialEnergy()
        ene = ene.value_in_unit(kilocalories_per_mole)
        # Make sure the energy is relatively close to the value we get with
        # Amber using this force field.
        self.assertAlmostEqual(-7099.44989739/ene, 1, places=3)

    def test_NBFIX_noLongRange(self):
        """Test prmtop files with NBFIX LJ modifications w/out long-range correction"""
        system = prmtop3.createSystem(nonbondedMethod=PME,
                                      nonbondedCutoff=8*angstroms)
        # Check the forces
        has_nonbond_force = has_custom_nonbond_force = False
        nonbond_exceptions = custom_nonbond_exclusions = 0
        for force in system.getForces():
            if isinstance(force, NonbondedForce):
                has_nonbond_force = True
                nonbond_exceptions = force.getNumExceptions()
            elif isinstance(force, CustomNonbondedForce):
                has_custom_nonbond_force = True
                custom_nonbond_exceptions = force.getNumExclusions()
                force.setUseLongRangeCorrection(False)
        self.assertTrue(has_nonbond_force)
        self.assertTrue(has_custom_nonbond_force)
        self.assertEqual(nonbond_exceptions, custom_nonbond_exceptions)
        integrator = VerletIntegrator(1.0*femtoseconds)
        # Use reference platform, since it should always be present and
        # 'working', and the system is plenty small so this won't be too slow
        sim = Simulation(prmtop3.topology, system, integrator, Platform.getPlatform('Reference'))
        # Check that the energy is about what we expect it to be
        sim.context.setPositions(inpcrd3.getPositions())
        ene = sim.context.getState(getEnergy=True, enforcePeriodicBox=True).getPotentialEnergy()
        ene = ene.value_in_unit(kilocalories_per_mole)
        # Make sure the energy is relatively close to the value we get with
        # Amber using this force field.
        self.assertAlmostEqual(-7042.3903307/ene, 1, places=3)

    def test_HAngle(self):
        """ Test that HAngle constraints are properly handled for all hydrogens """
        system = prmtop6.createSystem(nonbondedMethod=PME,
                                      nonbondedCutoff=1*nanometers,
                                      constraints=HBonds)
        self.assertEqual(system.getForce(0).getNumBonds(), 0)
        self.assertEqual(system.getNumParticles(), 3000)
        self.assertEqual(system.getNumConstraints(), 2000)
        self.assertEqual(system.getForce(1).getNumAngles(), 1000)

        system = prmtop6.createSystem(nonbondedMethod=PME,
                                      nonbondedCutoff=1*nanometers,
                                      constraints=HAngles)
        self.assertEqual(system.getForce(0).getNumBonds(), 0)
        self.assertEqual(system.getNumParticles(), 3000)
        self.assertEqual(system.getNumConstraints(), 3000)
        self.assertEqual(system.getForce(1).getNumAngles(), 0)

    def test_LJ1264(self):
        """Test prmtop with 12-6-4 vdW potential implemented"""
        system = prmtop4.createSystem(nonbondedMethod=PME,
                                      nonbondedCutoff=8*angstroms)
        # Check the forces
        has_nonbond_force = has_custom_nonbond_force = False
        nonbond_exceptions = custom_nonbond_exclusions = 0
        for force in system.getForces():
            if isinstance(force, NonbondedForce):
                has_nonbond_force = True
                nonbond_exceptions = force.getNumExceptions()
                force.setUseDispersionCorrection(False)
            elif isinstance(force, CustomNonbondedForce):
                self.assertTrue(force.getUseLongRangeCorrection())
                has_custom_nonbond_force = True
                custom_nonbond_exceptions = force.getNumExclusions()
                force.setUseLongRangeCorrection(False)
        self.assertTrue(has_nonbond_force)
        self.assertTrue(has_custom_nonbond_force)
        self.assertEqual(nonbond_exceptions, custom_nonbond_exceptions)
        # Make sure the periodic box vectors match the ones in the inpcrd file, which are different from
        # the ones in the prmtop file.
        systemBox = system.getDefaultPeriodicBoxVectors()
        topologyBox = prmtop4.topology.getPeriodicBoxVectors()
        for i in range(3):
            for j in range(3):
                self.assertEqual(inpcrd4.boxVectors[i][j], systemBox[i][j])
                self.assertEqual(inpcrd4.boxVectors[i][j], topologyBox[i][j])
        integrator = VerletIntegrator(1.0*femtoseconds)
        # Use reference platform, since it should always be present and
        # 'working', and the system is plenty small so this won't be too slow
        sim = Simulation(prmtop4.topology, system, integrator, Platform.getPlatform('Reference'))
        # Check that the energy is about what we expect it to be
        sim.context.setPositions(inpcrd4.positions)
        ene = sim.context.getState(getEnergy=True, enforcePeriodicBox=True).getPotentialEnergy()
        ene = ene.value_in_unit(kilocalories_per_mole)
        # Make sure the energy is relatively close to the value we get with
        # Amber using this force field.
        self.assertAlmostEqual(-7307.2735621/ene, 1, places=3)

    def test_triclinicParm(self):
        """ Check that triclinic unit cells work correctly """
        system = prmtop5.createSystem(nonbondedMethod=PME)
        refa = Vec3(4.48903851, 0.0, 0.0) * nanometer
        refb = Vec3(-1.4963460492639706, 4.232306137924705, 0.0) * nanometer
        refc = Vec3(-1.4963460492639706, -2.116152812842565, 3.6652847799064165) * nanometer
        a, b, c = system.getDefaultPeriodicBoxVectors()
        la = norm(a)
        lb = norm(b)
        lc = norm(c)
        diffa = a - refa
        diffb = b - refb
        diffc = c - refc
        self.assertAlmostEqual(norm(diffa)/nanometers, 0)
        self.assertAlmostEqual(norm(diffb)/nanometers, 0)
        self.assertAlmostEqual(norm(diffc)/nanometers, 0)
        self.assertAlmostEqual(dot(a, b)/la/lb, cos(109.4712190*degrees))
        self.assertAlmostEqual(dot(a, c)/la/lc, cos(109.4712190*degrees))
        self.assertAlmostEqual(dot(c, b)/lc/lb, cos(109.4712190*degrees))
        self.assertAlmostEqual(la/nanometers, 4.48903851)
        self.assertAlmostEqual(lb/nanometers, 4.48903851)
        self.assertAlmostEqual(lc/nanometers, 4.48903851)
        # Now make sure that the context builds correctly; then we can bail
        self.assertTrue(Context(system, VerletIntegrator(1*femtoseconds)))

    def test_ImplicitSolventForces(self):
        """Compute forces for different implicit solvent types, and compare them to ones generated with a previous version of OpenMM to ensure they haven't changed."""

        solventType = [HCT, OBC1, OBC2, GBn, GBn2]
        nonbondedMethod = [NoCutoff, CutoffNonPeriodic, CutoffNonPeriodic, NoCutoff, NoCutoff]
        salt = [0.0, 0.0, 0.5, 0.5, 0.0]*(moles/liter)
        file = ['HCT_NoCutoff', 'OBC1_NonPeriodic', 'OBC2_NonPeriodic_Salt', 'GBn_NoCutoff_Salt', 'GBn2_NoCutoff']
        pdb = PDBFile('systems/alanine-dipeptide-implicit.pdb')
        for i in range(5):
            system = prmtop2.createSystem(implicitSolvent=solventType[i], nonbondedMethod=nonbondedMethod[i], implicitSolventSaltConc=salt[i])
            integrator = VerletIntegrator(0.001)
            context = Context(system, integrator, Platform.getPlatform("Reference"))
            context.setPositions(pdb.positions)
            state1 = context.getState(getForces=True)
            with open('systems/alanine-dipeptide-implicit-forces/'+file[i]+'.xml') as infile:
                state2 = XmlSerializer.deserialize(infile.read())
            for f1, f2, in zip(state1.getForces().value_in_unit(kilojoules_per_mole/nanometer), state2.getForces().value_in_unit(kilojoules_per_mole/nanometer)):
                diff = norm(f1-f2)
                self.assertTrue(diff < 0.1 or diff/norm(f1) < 1e-4)

    def test_LCPO(self):
        """Compute LCPO energy and compare it to a reference value from Amber."""

        prmtopLCPO = AmberPrmtopFile('systems/lcpo_test.prmtop')
        pdb = PDBFile('systems/lcpo_test.pdb')
        systemNone = prmtopLCPO.createSystem(implicitSolvent=GBn2, sasaMethod=None)
        systemLCPO = prmtopLCPO.createSystem(implicitSolvent=GBn2, sasaMethod='LCPO')
        contextNone = Context(systemNone, VerletIntegrator(0.001), Platform.getPlatformByName("Reference"))
        contextLCPO = Context(systemLCPO, VerletIntegrator(0.001), Platform.getPlatformByName("Reference"))
        contextNone.setPositions(pdb.positions)
        contextLCPO.setPositions(pdb.positions)
        energyRef = 14.1908 * kilocalorie_per_mole
        energyLCPO = contextLCPO.getState(energy=True).getPotentialEnergy() - contextNone.getState(energy=True).getPotentialEnergy()
        self.assertAlmostEqual(energyLCPO.value_in_unit(kilocalorie_per_mole), energyRef.value_in_unit(kilocalorie_per_mole), 4)

    def test_LCPOInvalid(self):
        """Check that LCPO parameter assignment fails instead of assigning incorrect parameters for unsupported atom types."""

        prmtop = AmberPrmtopFile('systems/lcpo_invalid.prmtop')
        with self.assertRaisesRegex(ValueError, 'atomic number 8.+2 bonds.+0 bonds excluding H'):
            prmtop.createSystem(implicitSolvent=GBn2, sasaMethod='LCPO')

    def testSwitchFunction(self):
        """ Tests the switching function option in AmberPrmtopFile """
        system = prmtop1.createSystem(nonbondedMethod=PME,
                                      nonbondedCutoff=1*nanometer,
                                      switchDistance=0.8*nanometer)
        for force in system.getForces():
            if isinstance(force, NonbondedForce):
                self.assertTrue(force.getUseSwitchingFunction())
                self.assertEqual(force.getSwitchingDistance(), 0.8*nanometer)
                break
        else:
            assert False, 'Did not find expected nonbonded force!'

        # Check error handling
        system = prmtop1.createSystem(nonbondedMethod=PME,
                                      nonbondedCutoff=1*nanometer)
        for force in system.getForces():
            if isinstance(force, NonbondedForce):
                self.assertFalse(force.getUseSwitchingFunction())
                break
        else:
            assert False, 'Did not find expected nonbonded force!'

        self.assertRaises(ValueError, lambda:
                prmtop1.createSystem(nonbondedMethod=PME,
                    nonbondedCutoff=1*nanometer, switchDistance=-1)
        )
        self.assertRaises(ValueError, lambda:
                prmtop1.createSystem(nonbondedMethod=PME,
                    nonbondedCutoff=1*nanometer, switchDistance=1.2)
        )

    def test_with_dcd_reporter(self):
        """Check that an amber simulation like the docs example works with a DCD reporter."""

        temperature = 50*kelvin

        prmtop = prmtop4  # Mg + water
        inpcrd = inpcrd4  # Mg + water
        system = prmtop.createSystem(nonbondedMethod=PME, nonbondedCutoff=1*nanometer, constraints=HBonds)
        system.addForce(MonteCarloBarostat(1.0 * atmospheres, temperature, 1))

        integrator = LangevinIntegrator(temperature, 1.0 / picosecond, 0.0001 * picoseconds)

        simulation = Simulation(prmtop.topology, system, integrator)
        simulation.context.setPositions(inpcrd.positions)

        fname = tempfile.mktemp(suffix='.dcd')
        simulation.reporters.append(DCDReporter(fname, 1))  # This is an explicit test for the bugs in issue #850
        simulation.step(5)
        del simulation
        os.remove(fname)

    def testChamber(self):
        """Test a prmtop file created with Chamber."""
        prmtop = AmberPrmtopFile('systems/ala3_solv.parm7')
        crd = CharmmCrdFile('systems/ala3_solv.crd')
        system = prmtop.createSystem()
        for i,f in enumerate(system.getForces()):
            f.setForceGroup(i)
        integrator = VerletIntegrator(0.001)
        context = Context(system, integrator, Platform.getPlatform('Reference'))
        context.setPositions(crd.positions)
        
        # Compare to energies computed with pytraj.energy_decomposition()
        
        energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        self.assertAlmostEqual(energy, -7806.981602, delta=5e-4*abs(energy))
        components = {}
        for i,f in enumerate(system.getForces()):
            components[f.getName()] = context.getState(getEnergy=True, groups={i}).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        self.assertAlmostEqual(components['HarmonicBondForce'], 1.13242125)
        self.assertAlmostEqual(components['HarmonicAngleForce'], 1.06880188)
        self.assertAlmostEqual(components['UreyBradleyForce'], 0.06142407)
        self.assertAlmostEqual(components['PeriodicTorsionForce'], 7.81143025)
        self.assertAlmostEqual(components['ImproperTorsionForce'], 2.66453526e-14, delta=1e-6)
        self.assertAlmostEqual(components['CMAPTorsionForce'], 0.12679003)
        self.assertAlmostEqual(components['CustomNonbondedForce'], 909.28136359)
        self.assertAlmostEqual(components['NonbondedForce'], -9007.16903192+277.35152722+3.35367163, delta=5e-4*abs(components['NonbondedForce']))

    def testGBneckRadii(self):
        """ Tests that GBneck radii limits are correctly enforced """
        from openmm.app.internal.customgbforces import GBSAGBnForce
        f = GBSAGBnForce()
        # Make sure legal parameters do not raise
        f.addParticle([0, 0.1, 0.5])
        f.addParticle([0, 0.2, 0.5])
        f.addParticle([0, 0.15, 0.5])
        # Now make sure that out-of-range parameters *do* raise
        self.assertRaises(ValueError, lambda: f.addParticle([0, 0.9, 0.5]))
        self.assertRaises(ValueError, lambda: f.addParticle([0, 0.21, 0.5]))

    def testNucleicGBParametes(self):
        """Test that correct GB parameters are used for nucleic acids."""
        prmtop = AmberPrmtopFile('systems/DNA_mbondi3.prmtop')
        inpcrd = AmberInpcrdFile('systems/DNA_mbondi3.inpcrd')
        sanderEnergy = [-19223.87993545, -19527.40433175, -19788.1070698]
        for solvent, expectedEnergy in zip([OBC2, GBn, GBn2], sanderEnergy):
            system = prmtop.createSystem(implicitSolvent=solvent, sasaMethod=None)
            for f in system.getForces():
                if isinstance(f, CustomGBForce) or isinstance(f, GBSAOBCForce):
                    f.setForceGroup(1)
            integrator = VerletIntegrator(0.001)
            context = Context(system, integrator, Platform.getPlatform('Reference'))
            context.setPositions(inpcrd.positions)
            energy = context.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
            self.assertAlmostEqual(energy, expectedEnergy, delta=5e-4*abs(energy))

    def testAmberCMAP(self):
        """Check that CMAP energy calculation compared to AMber."""
        temperature = 50*kelvin
        conversion = 4.184 # 4.184 kJ/mol
        sander_CMAP_E = 8.2864 # CMAP energy calculated by Amber, unit kcal/mol

        prmtop = prmtop7  # systems/18protein.parm7
        inpcrd = inpcrd7  # systems/18protein.rst7

        system = prmtop.createSystem(nonbondedMethod=PME, nonbondedCutoff=1.2)
        integrator = LangevinIntegrator(temperature, 1.0 / picosecond, 0.002 * picoseconds)

        simulation = Simulation(prmtop.topology, system, integrator)
        simulation.context.setPositions(inpcrd.positions)

        for i, force in enumerate(system.getForces()):
            force.setForceGroup(i)
            
        simulation.context.reinitialize(True)

        for i in range(system.getNumForces()):
            if i == 3: # 3 indicates CMAP force
#                print(simulation.context.getState(getEnergy=True, groups=1<<i).getPotentialEnergy().value_in_unit(kilojoules_per_mole))
                OpenMM_CMAP_E = simulation.context.getState(getEnergy=True, groups=1<<i).getPotentialEnergy().value_in_unit(kilojoules_per_mole)/conversion
                self.assertAlmostEqual(OpenMM_CMAP_E, sander_CMAP_E, places=4)

    def testEPConstraints(self):
        """Test different types of constraints when using extra particles"""
        prmtop = AmberPrmtopFile('systems/peptide_with_tip4p.prmtop')
        for constraints in (HBonds, AllBonds):
            system = prmtop.createSystem(constraints=constraints)
            integrator = VerletIntegrator(0.001*picoseconds)
            # If a constraint was added to a massless particle, this will throw an exception.
            context = Context(system, integrator, Platform.getPlatform('Reference'))

    def testWaterBonds(self):
        """Test that water molecules have the right set of bonds"""
        top = prmtop1.topology
        for residue in top.residues():
            if residue.name == 'HOH':
                bonds = list(residue.bonds())
                self.assertEqual(2, len(bonds))
                for a1, a2 in bonds:
                    self.assertTrue(a1.element == elem.oxygen or a2.element == elem.oxygen)
                    self.assertTrue(a1.element == elem.hydrogen or a2.element == elem.hydrogen)

    def testFlexibleConstraints(self):
        """Test the flexibleConstraints option"""
        energies = {}
        forces = {}
        for flexibleConstraints in [False, True]:
            system = prmtop1.createSystem(nonbondedMethod=PME, constraints=HAngles, flexibleConstraints=flexibleConstraints)
            for i, f in enumerate(system.getForces()):
                f.setForceGroup(i)
            integrator = VerletIntegrator(1.0*femtoseconds)
            sim = Simulation(prmtop1.topology, system, integrator, Platform.getPlatform('Reference'))
            sim.context.setPositions(inpcrd1.positions)
            energies[flexibleConstraints] = {}
            for i, f in enumerate(system.getForces()):
                forces[i] = f
                energies[flexibleConstraints][i] = sim.context.getState(getEnergy=True, groups={i}).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
        for i, f in forces.items():
            delta = 1e-5*abs(energies[True][i])
            if isinstance(f, HarmonicBondForce) or isinstance(f, HarmonicAngleForce):
                self.assertNotAlmostEqual(energies[True][i], energies[False][i], delta=delta)
            else:
                self.assertAlmostEqual(energies[True][i], energies[False][i], delta=delta)

    def _writePrmtopWithPeriodicity(self, src, dest, periodicities):
        """Copy a prmtop, replacing the DIHEDRAL_PERIODICITY values."""
        with open(src) as infile:
            lines = infile.readlines()
        start = None
        for i, line in enumerate(lines):
            if line.startswith('%FLAG DIHEDRAL_PERIODICITY'):
                start = i
                break
        self.assertIsNotNone(start)
        dataStart = start + 2
        dataEnd = dataStart
        while dataEnd < len(lines) and not lines[dataEnd].startswith('%FLAG'):
            dataEnd += 1
        formatted = []
        for i in range(0, len(periodicities), 5):
            formatted.append(''.join('%16.8E' % p for p in periodicities[i:i+5]) + '\n')
        with open(dest, 'w') as outfile:
            outfile.writelines(lines[:dataStart])
            outfile.writelines(formatted)
            outfile.writelines(lines[dataEnd:])

    def _periodicTorsionForce(self, system):
        for force in system.getForces():
            if isinstance(force, PeriodicTorsionForce):
                return force
        self.fail('System has no PeriodicTorsionForce')

    def _systemTorsionEnergy(self, system, positions):
        torsionGroup = None
        for i, force in enumerate(system.getForces()):
            force.setForceGroup(i)
            if isinstance(force, PeriodicTorsionForce):
                torsionGroup = i
        self.assertIsNotNone(torsionGroup)
        context = Context(system, VerletIntegrator(0.001), Platform.getPlatformByName('Reference'))
        context.setPositions(positions)
        return context.getState(getEnergy=True, groups={torsionGroup}).getPotentialEnergy().value_in_unit(kilocalories_per_mole)

    def _termsTorsionEnergy(self, nAtoms, terms, positions):
        system = System()
        for i in range(nAtoms):
            system.addParticle(1.0)
        force = PeriodicTorsionForce()
        for term in terms:
            force.addTorsion(term[0], term[1], term[2], term[3], term[6], term[5], term[4])
        system.addForce(force)
        context = Context(system, VerletIntegrator(0.001), Platform.getPlatformByName('Reference'))
        context.setPositions(positions)
        return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)

    def testNegativeDihedralPeriodicityExpansion(self):
        """Negative DIHEDRAL_PERIODICITY expands multi-term torsions the way Amber does."""
        src = 'systems/alanine-dipeptide-implicit.prmtop'
        original = PrmtopLoader(src)
        originalPeriodicity = [float(p) for p in original._raw_data['DIHEDRAL_PERIODICITY']]
        originalForce = [float(k) for k in original._raw_data['DIHEDRAL_FORCE_CONSTANT']]
        originalPhase = [float(p) for p in original._raw_data['DIHEDRAL_PHASE']]
        original14 = original.get14Interactions()

        # Type 1 (periodicity 1) continues into type 2, matching a two-term chain.
        chained = list(originalPeriodicity)
        chained[0] = -abs(chained[0])
        fd, path = tempfile.mkstemp(suffix='.prmtop')
        os.close(fd)
        try:
            self._writePrmtopWithPeriodicity(src, path, chained)
            loader = PrmtopLoader(path)
            expanded = loader.getDihedrals()
            expected = []
            pointers = original._raw_data['DIHEDRALS_INC_HYDROGEN'] + original._raw_data['DIHEDRALS_WITHOUT_HYDROGEN']
            kcal_to_kj = kilocalorie_per_mole.conversion_factor_to(kilojoule_per_mole)
            for ii in range(0, len(pointers), 5):
                atoms = (int(pointers[ii])//3, int(pointers[ii+1])//3,
                         abs(int(pointers[ii+2]))//3, abs(int(pointers[ii+3]))//3)
                iType = int(pointers[ii+4]) - 1
                expected.append(atoms + (originalForce[iType]*kcal_to_kj, originalPhase[iType],
                                         int(abs(originalPeriodicity[iType]) + 0.5)))
                if iType == 0:
                    expected.append(atoms + (originalForce[1]*kcal_to_kj, originalPhase[1],
                                             int(abs(originalPeriodicity[1]) + 0.5)))
            self.assertEqual(len(expanded), len(expected))
            for found, want in zip(expanded, expected):
                self.assertEqual(found[:4], want[:4])
                self.assertAlmostEqual(found[4], want[4])
                self.assertAlmostEqual(found[5], want[5])
                self.assertEqual(found[6], want[6])
            self.assertEqual(len(loader.get14Interactions()), len(original14))

            prmtop = AmberPrmtopFile(path)
            system = prmtop.createSystem()
            force = self._periodicTorsionForce(system)
            self.assertEqual(force.getNumTorsions(), len(expected))
            for i, want in enumerate(expected):
                p1, p2, p3, p4, periodicity, phase, k = force.getTorsionParameters(i)
                self.assertEqual((p1, p2, p3, p4), want[:4])
                self.assertEqual(periodicity, want[6])
                self.assertAlmostEqual(phase.value_in_unit(radians), want[5])
                self.assertAlmostEqual(k.value_in_unit(kilojoules_per_mole), want[4])

            pdb = PDBFile('systems/alanine-dipeptide-implicit.pdb')
            energy = self._systemTorsionEnergy(system, pdb.positions)
            expectedEnergy = self._termsTorsionEnergy(prmtop.topology.getNumAtoms(), expected, pdb.positions)
            self.assertAlmostEqual(energy, expectedEnergy, places=8)
        finally:
            os.remove(path)

    def testNegativeDihedralPeriodicityThreeTermChain(self):
        """A chain of negative periodicities continues until the first positive type."""
        src = 'systems/alanine-dipeptide-implicit.prmtop'
        original = PrmtopLoader(src)
        periodicity = [float(p) for p in original._raw_data['DIHEDRAL_PERIODICITY']]
        forceConstant = [float(k) for k in original._raw_data['DIHEDRAL_FORCE_CONSTANT']]
        phase = [float(p) for p in original._raw_data['DIHEDRAL_PHASE']]
        # Types 1 and 2 stay negative; type 3 is the first positive terminator.
        # Use |n| = 4 on type 1 so a truncating round (int(0.5+p) -> 3) would fail.
        chained = list(periodicity)
        chained[0] = -4.0
        chained[1] = -abs(chained[1])
        fd, path = tempfile.mkstemp(suffix='.prmtop')
        os.close(fd)
        try:
            self._writePrmtopWithPeriodicity(src, path, chained)
            loader = PrmtopLoader(path)
            expanded = loader.getDihedrals()
            pointers = original._raw_data['DIHEDRALS_INC_HYDROGEN'] + original._raw_data['DIHEDRALS_WITHOUT_HYDROGEN']
            kcal_to_kj = kilocalorie_per_mole.conversion_factor_to(kilojoule_per_mole)
            expected = []
            for ii in range(0, len(pointers), 5):
                atoms = (int(pointers[ii])//3, int(pointers[ii+1])//3,
                         abs(int(pointers[ii+2]))//3, abs(int(pointers[ii+3]))//3)
                iType = int(pointers[ii+4]) - 1
                termTypes = [iType]
                if iType == 0:
                    termTypes = [0, 1, 2]
                elif iType == 1:
                    termTypes = [1, 2]
                for termType in termTypes:
                    n = 4 if termType == 0 else int(abs(periodicity[termType]) + 0.5)
                    expected.append(atoms + (forceConstant[termType]*kcal_to_kj, phase[termType], n))
            self.assertEqual(len(expanded), len(expected))
            for found, want in zip(expanded, expected):
                self.assertEqual(found[:4], want[:4])
                self.assertAlmostEqual(found[4], want[4])
                self.assertAlmostEqual(found[5], want[5])
                self.assertEqual(found[6], want[6])
            # Type 1 must keep |n| = 4; int(0.5 + (-4)) would have produced 3.
            self.assertEqual(expanded[0][6], 4)

            prmtop = AmberPrmtopFile(path)
            system = prmtop.createSystem()
            force = self._periodicTorsionForce(system)
            self.assertEqual(force.getNumTorsions(), len(expected))
            pdb = PDBFile('systems/alanine-dipeptide-implicit.pdb')
            energy = self._systemTorsionEnergy(system, pdb.positions)
            expectedEnergy = self._termsTorsionEnergy(prmtop.topology.getNumAtoms(), expected, pdb.positions)
            self.assertAlmostEqual(energy, expectedEnergy, places=8)
        finally:
            os.remove(path)

    def testMalformedNegativeDihedralPeriodicity(self):
        """Unterminated or out-of-range negative DIHEDRAL_PERIODICITY chains raise."""
        src = 'systems/alanine-dipeptide-implicit.prmtop'
        original = PrmtopLoader(src)
        periodicity = [float(p) for p in original._raw_data['DIHEDRAL_PERIODICITY']]

        unterminated = list(periodicity)
        unterminated[-1] = -abs(unterminated[-1])
        fd, path = tempfile.mkstemp(suffix='.prmtop')
        os.close(fd)
        try:
            self._writePrmtopWithPeriodicity(src, path, unterminated)
            loader = PrmtopLoader(path)
            with self.assertRaisesRegex(Exception, 'DIHEDRAL_PERIODICITY'):
                loader.getDihedrals()
            # A failed parse must not cache a partial dihedral list.
            self.assertFalse(hasattr(loader, '_dihedralList'))
            with self.assertRaisesRegex(Exception, 'DIHEDRAL_PERIODICITY'):
                loader.getDihedrals()
            with self.assertRaisesRegex(Exception, 'DIHEDRAL_PERIODICITY'):
                AmberPrmtopFile(path).createSystem()
        finally:
            os.remove(path)

        # Point one dihedral at a type past the end of DIHEDRAL_PERIODICITY.
        with open(src) as infile:
            text = infile.read()
        fd, path = tempfile.mkstemp(suffix='.prmtop')
        os.close(fd)
        try:
            # The first hydrogen dihedral uses type 1; replace that ICP with 99.
            old = '      15      12      18      21       1'
            new = '      15      12      18      21      99'
            self.assertIn(old, text)
            with open(path, 'w') as outfile:
                outfile.write(text.replace(old, new, 1))
            with self.assertRaisesRegex(Exception, 'DIHEDRAL_PERIODICITY'):
                AmberPrmtopFile(path).createSystem()
        finally:
            os.remove(path)

        # Half-up rounding of |p|; 0.4 rounds to 0 and must be rejected.
        roundedToZero = list(periodicity)
        roundedToZero[0] = 0.4
        fd, path = tempfile.mkstemp(suffix='.prmtop')
        os.close(fd)
        try:
            self._writePrmtopWithPeriodicity(src, path, roundedToZero)
            with self.assertRaisesRegex(Exception, 'periodicity less than 1'):
                PrmtopLoader(path).getDihedrals()
        finally:
            os.remove(path)

    def _formatPrmtopReals(self, values):
        lines = []
        for i in range(0, len(values), 5):
            lines.append(''.join('%16.8E' % v for v in values[i:i+5]) + '\n')
        return lines

    def _writePrmtopWithScaleFactors(self, src, dest, periodicities, scee, scnb):
        """Copy a prmtop, replacing periodicity and 1-4 scale factors."""
        self._writePrmtopWithPeriodicity(src, dest, periodicities)
        with open(dest) as infile:
            lines = infile.readlines()
        filtered = []
        skip = False
        for line in lines:
            if line.startswith('%FLAG SCEE_SCALE_FACTOR') or line.startswith('%FLAG SCNB_SCALE_FACTOR'):
                skip = True
                continue
            if skip:
                if line.startswith('%FLAG'):
                    skip = False
                else:
                    continue
            filtered.append(line)
        insertAt = len(filtered)
        for i, line in enumerate(filtered):
            if line.startswith('%FLAG DIHEDRAL_PHASE'):
                insertAt = i + 2
                while insertAt < len(filtered) and not filtered[insertAt].startswith('%FLAG'):
                    insertAt += 1
                break
        block = (['%FLAG SCEE_SCALE_FACTOR\n', '%FORMAT(5E16.8)\n']
                 + self._formatPrmtopReals(scee)
                 + ['%FLAG SCNB_SCALE_FACTOR\n', '%FORMAT(5E16.8)\n']
                 + self._formatPrmtopReals(scnb))
        with open(dest, 'w') as outfile:
            outfile.writelines(filtered[:insertAt])
            outfile.writelines(block)
            outfile.writelines(filtered[insertAt:])

    def _nonbondedException(self, system, iAtom, lAtom):
        pair = (min(iAtom, lAtom), max(iAtom, lAtom))
        for force in system.getForces():
            if isinstance(force, NonbondedForce):
                for i in range(force.getNumExceptions()):
                    p1, p2, chargeProd, sigma, epsilon = force.getExceptionParameters(i)
                    if (min(p1, p2), max(p1, p2)) == pair:
                        return chargeProd, epsilon
        self.fail('No 1-4 exception for atoms %d-%d' % (iAtom, lAtom))

    def testNegativeDihedralPeriodicityUsesTerminal14Scales(self):
        """1-4 SCEE/SCNB come from the positive terminal type of a multi-term chain."""
        src = 'systems/alanine-dipeptide-implicit.prmtop'
        original = PrmtopLoader(src)
        periodicity = [float(p) for p in original._raw_data['DIHEDRAL_PERIODICITY']]
        chained = list(periodicity)
        chained[0] = -abs(chained[0])
        # Distinct factors on the start type versus the positive terminal type.
        scee = [1.2] * len(periodicity)
        scnb = [2.0] * len(periodicity)
        scee[0], scnb[0] = 4.0, 8.0
        scee[1], scnb[1] = 1.5, 3.0
        # First hydrogen dihedral is type 1 with a real 1-4 pair: atoms 5 and 7.
        iAtom, lAtom = 5, 7
        original14 = [entry for entry in original.get14Interactions()
                      if (min(entry[0], entry[1]), max(entry[0], entry[1])) == (iAtom, lAtom)]
        self.assertEqual(len(original14), 1)
        unscaledCharge = original14[0][2]
        unscaledEpsilon = original14[0][4]
        fd, path = tempfile.mkstemp(suffix='.prmtop')
        os.close(fd)
        try:
            self._writePrmtopWithScaleFactors(src, path, chained, scee, scnb)
            loader = PrmtopLoader(path)
            interactions = [entry for entry in loader.get14Interactions()
                            if (min(entry[0], entry[1]), max(entry[0], entry[1])) == (iAtom, lAtom)]
            self.assertEqual(len(interactions), 1)
            self.assertAlmostEqual(interactions[0][5], scee[1])
            self.assertAlmostEqual(interactions[0][6], scnb[1])
            self.assertNotAlmostEqual(interactions[0][5], scee[0])
            self.assertNotAlmostEqual(interactions[0][6], scnb[0])

            system = AmberPrmtopFile(path).createSystem()
            chargeProd, epsilon = self._nonbondedException(system, iAtom, lAtom)
            chargeProd = chargeProd.value_in_unit(elementary_charge**2)
            epsilon = epsilon.value_in_unit(kilojoules_per_mole)
            expectedCharge = unscaledCharge / scee[1]
            expectedEpsilon = unscaledEpsilon / scnb[1]
            startCharge = unscaledCharge / scee[0]
            startEpsilon = unscaledEpsilon / scnb[0]
            self.assertAlmostEqual(chargeProd, expectedCharge)
            self.assertAlmostEqual(epsilon, expectedEpsilon)
            self.assertGreater(abs(chargeProd - startCharge), 1e-6)
            self.assertGreater(abs(epsilon - startEpsilon), 1e-6)
        finally:
            os.remove(path)

if __name__ == '__main__':
    unittest.main()
