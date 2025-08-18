
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_hyb_gga_xc_camy_pbeh_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_camy_pbeh", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-3.009343857658015e-01, -2.812157173735934e-01, -2.222037394424309e-01, -1.162553008161714e-01, -6.301627793964878e-02, -1.641676725914905e-02, -3.070868289721909e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_hyb_gga_xc_camy_pbeh_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_camy_pbeh", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-3.438836635543532e-01, -3.438151155693305e-01, -3.036534161282132e-01, -3.036109353677126e-01, -1.833580260135325e-01, -1.835643680076815e-01, -1.422908617087371e-01, -1.185003935651108e-01, -6.254523050350366e-02, 3.421548696289698e-01, -2.192779002623187e-02, -2.177077775623357e-02, -4.433241115439380e-04, -3.151632493903500e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_gga_xc_camy_pbeh_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_xc_camy_pbeh", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([7.243316348232825e-06, 9.190971700708736e-05, 7.440240969271145e-06, -1.084042426416597e-04, 2.980993506782570e-04, -1.073516360138294e-04, -4.036729379100195e-02, 6.249948659585066e-03, -4.024486165657688e-02, 5.132092093175009e-01, 6.762268918356342e+00, 3.159031321505297e+00, -4.259641346691586e+01, 2.258698854598492e+01, 9.872332144180017e+00, -2.255262344193490e-01, 3.357174600528245e-04, -2.105904590224234e-01, -1.034552035870067e+00, 3.213127366788082e-06, -1.480855497056693e+00])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
