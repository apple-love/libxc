
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_hyb_gga_xc_lc_wpbe_whs_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lc_wpbe_whs", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-1.634470074960733e+00, -1.108180088889975e+00, -2.152325109088349e-01, -4.944949039205360e-02, -4.359898502107796e-03, -1.814502242425370e-05, -1.237640080062206e-10])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_hyb_gga_xc_lc_wpbe_whs_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lc_wpbe_whs", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-2.143721708078390e+00, -2.145720357341409e+00, -1.409683836742340e+00, -1.410946758774077e+00, -2.166808577472016e-01, -2.168294572789503e-01, -8.512948183813969e-02, -9.767213074559540e-02, -1.172933532405083e-02, 3.428185822405135e-01, -3.684793025818606e-05, -3.604247089982343e-05, -2.979998256816497e-10, -1.070694357145766e-10])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_gga_xc_lc_wpbe_whs_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_lc_wpbe_whs", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-1.956691539963190e-04, 9.190971700708736e-05, -1.948413891104438e-04, -7.991337684939129e-04, 2.980993506782570e-04, -7.961362142636252e-04, -6.344198385668547e-02, 6.249948659585066e-03, -6.328615277788620e-02, 2.850371610286360e+00, 6.762268918356342e+00, 3.381125101542767e+00, 9.202903709330982e+00, 2.258698854598492e+01, 1.129349427298226e+01, 1.553039190783279e-04, 3.357174600528245e-04, 1.565965507172236e-04, 1.606562210503395e-06, 3.213127366788082e-06, 1.606563147482305e-06])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
