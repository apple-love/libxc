
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_hyb_gga_xc_hse12s_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_hse12s", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-1.140364830505516e+00, -8.328487800604243e-01, -2.928486108905610e-01, -1.455298092258504e-01, -7.714947119345091e-02, -2.052547552052057e-02, -3.838587057590288e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_hyb_gga_xc_hse12s_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_hse12s", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-1.449495555866119e+00, -1.450618364274521e+00, -1.011917350375706e+00, -1.012611403912548e+00, -2.953978830255802e-01, -2.955729804375700e-01, -1.831501659525420e-01, -1.237431678908754e-01, -7.713212262672402e-02, 3.419889378767925e-01, -2.744115243593854e-02, -2.724272846313730e-02, -5.541559837458838e-04, -3.939544276069425e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_gga_xc_hse12s_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_hse12s", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-1.076503471841430e-04, 9.190971700708736e-05, -1.070793277854874e-04, -5.089545923398554e-04, 2.980993506782570e-04, -5.068062478603101e-04, -4.109500112933864e-02, 6.249948659585066e-03, -4.095519231192931e-02, 2.379596364948187e-01, 6.762268918356342e+00, 3.381134459178171e+00, -4.931020913657486e+01, 2.258698854598492e+01, 1.129349427299246e+01, 1.678587300264123e-04, 3.357174600528245e-04, 1.678587300264123e-04, 1.606563683394041e-06, 3.213127366788082e-06, 1.606563683394041e-06])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
