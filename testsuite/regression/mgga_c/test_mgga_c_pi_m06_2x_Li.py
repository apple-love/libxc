
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_mgga_c_pi_m06_2x_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-5.300253644747749e-02, -4.541748799196438e-02, -2.431600408001877e-02, 1.387652529994783e-03, 3.161973779679538e-08, 1.675000230472814e-02, 5.569094896240585e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_mgga_c_pi_m06_2x_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-1.088447294755956e-02, -1.065546095548453e-02, -5.419166207557530e-02, -5.402403184075605e-02, -1.013859662374128e-02, -1.254447264456748e-02, 2.871236898784389e-02, 3.293991647465954e-01, -1.603984452492753e-02, 2.043465787943278e-01, 3.008280916515854e-02, 2.606187249860177e-02, 8.175105444597357e-04, 8.897083858545061e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_mgga_c_pi_m06_2x_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-2.121732038316508e-04, 0.000000000000000e+00, -2.120543482874322e-04, -1.258321019814596e-04, 0.000000000000000e+00, -1.263389240461717e-04, -6.629322072493893e-03, 0.000000000000000e+00, -1.724852603601721e-03, -3.338396561360236e+01, 0.000000000000000e+00, -1.090803198919922e+02, 9.359706495840841e+01, 0.000000000000000e+00, -1.538782005105241e+06, 3.504273843976461e-01, 0.000000000000000e+00, -3.346991239437326e+02, -2.780615279874069e+01, 0.000000000000000e+00, -7.393357368907001e+06])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_mgga_c_pi_m06_2x_Li_2_vtau():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vtau"].flatten()
    ref_tgt = numpy.asarray([1.088587627264318e-02, 1.092062138218527e-02, 4.080991640224203e-03, 4.106205492304372e-03, -5.859428018897512e-04, -2.301695876897616e-03, 1.177922058497816e+00, 3.582302792327284e-03, -2.238350076625407e-01, 6.352452403887288e-04, 1.988961263750197e-06, 5.010430675621037e-03, 2.340767624591408e-14, 3.225322964825977e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
