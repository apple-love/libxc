
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_hyb_gga_xc_lc_wpbesol_whs_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lc_wpbesol_whs", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-1.516605633883708e+00, -9.880220111765085e-01, -1.244472220484205e-01, -3.402388377909610e-02, -3.509401759462614e-03, -8.041042295514813e-06, -5.500172210097695e-11])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_hyb_gga_xc_lc_wpbesol_whs_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lc_wpbesol_whs", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-2.072504349100424e+00, -2.074463586295203e+00, -1.352026135424395e+00, -1.353266323397315e+00, -1.409670274761173e-01, -1.409313050945265e-01, -5.753959198813242e-02, -1.061367979834917e-01, -1.217748313376317e-02, 4.670283516620309e-01, -1.634080194605336e-05, -1.598874023076130e-05, -1.324511791826023e-10, -4.751615849155661e-11])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_gga_xc_lc_wpbesol_whs_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lc_wpbesol_whs", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-8.929363540813708e-05, 8.057094003003933e-05, -8.885216588704059e-05, -3.682547619395984e-04, 2.747845524533765e-04, -3.666770942409949e-04, -4.122705133171500e-02, 9.764292986584008e-03, -4.119160958894089e-02, 2.379384422484335e+00, 4.978936063600433e+00, 2.489466449592251e+00, 1.580807492335497e+01, 3.188247312456187e+01, 1.594123656227892e+01, 3.507909179098384e-04, 7.058310791732535e-04, 3.510097169271555e-04, 3.380992419471214e-06, 6.761985420131574e-06, 3.380992605402156e-06])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
