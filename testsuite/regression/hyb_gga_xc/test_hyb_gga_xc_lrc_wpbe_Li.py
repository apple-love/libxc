
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_hyb_gga_xc_lrc_wpbe_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lrc_wpbe", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-1.687891647394192e+00, -1.160945139040140e+00, -2.595528982725687e-01, -6.488686908818239e-02, -6.828766818131006e-03, -3.259303628253769e-05, -2.200284682250894e-10])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_hyb_gga_xc_lrc_wpbe_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lrc_wpbe", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-2.195187079214975e+00, -2.197190760079069e+00, -1.458881466000548e+00, -1.460150271909830e+00, -2.588097552788866e-01, -2.589741677865764e-01, -1.077558269130071e-01, -9.769750532174630e-02, -1.477407668338318e-02, 3.428185814627338e-01, -6.657872693129913e-05, -6.509534763900810e-05, -5.297789630331876e-10, -1.903369068540322e-10])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_gga_xc_lrc_wpbe_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lrc_wpbe", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-2.014424606638627e-04, 9.190971700708736e-05, -2.005914024216367e-04, -8.279513322014127e-04, 2.980993506782570e-04, -8.248392341659397e-04, -6.780667773088832e-02, 6.249948659585066e-03, -6.763693665729502e-02, 2.414789762773677e+00, 6.762268918356342e+00, 3.381088356659775e+00, 4.960144529492895e+00, 2.258698854598492e+01, 1.129349427296010e+01, 1.060267398083153e-04, 3.357174600528245e-04, 1.123859901195467e-04, 1.606559020311283e-06, 3.213127366788082e-06, 1.606561984192809e-06])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
