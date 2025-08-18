
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_hyb_gga_xc_hjs_pbe_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_hjs_pbe", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-1.421256650110743e+00, -1.021641031258458e+00, -3.304970721287947e-01, -1.487658149704318e-01, -7.443193449677817e-02, -2.045988379791419e-02, -3.838580991593412e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_hyb_gga_xc_hjs_pbe_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_hjs_pbe", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-1.813318558188770e+00, -1.814793124293703e+00, -1.256116656063051e+00, -1.257048676497882e+00, -3.316184477176311e-01, -3.317543597685650e-01, -1.918722790752707e-01, -1.235974816351044e-01, -7.574959545323720e-02, 3.419889436340112e-01, -2.726464243052725e-02, -2.707265921140882e-02, -5.541542701095840e-04, -3.939536531630568e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_gga_xc_hjs_pbe_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_hjs_pbe", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-1.456761478558856e-04, 9.190971700708736e-05, -1.450160762011434e-04, -6.093140305489382e-04, 2.980993506782570e-04, -6.068824327063247e-04, -5.304435699337282e-02, 6.249948659585066e-03, -5.290719326757160e-02, 1.084603245813671e-01, 6.762268918356342e+00, 3.107033530498699e+00, -4.448745346219211e+01, 2.258698854598492e+01, 9.517923380242054e+00, -2.778344993649836e-01, 3.357174600528245e-04, -2.595332227624227e-01, -1.292669611232876e+00, 3.213127366788082e-06, -1.850346223125275e+00])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
