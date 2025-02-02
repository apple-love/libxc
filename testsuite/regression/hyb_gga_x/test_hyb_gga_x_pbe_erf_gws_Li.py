
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_hyb_gga_x_pbe_erf_gws_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_x_pbe_erf_gws", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-1.526369656933796e+00, -1.018556771534112e+00, -1.379098388065522e-01, -2.392410862484071e-02, -1.804583783000958e-03, -1.152338488386014e-05, -5.141594111620439e-11])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_hyb_gga_x_pbe_erf_gws_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_x_pbe_erf_gws", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-1.976514898212917e+00, -1.978625343082765e+00, -1.266233656709831e+00, -1.267566748808148e+00, -1.922307884012761e-01, -1.921894972067528e-01, -4.453597311196765e-02, -2.002848114446441e-05, -3.561897864350224e-03, -7.240486962873547e-10, -2.328541137769961e-05, -2.278163290645995e-05, 1.504472750553449e-12, -5.010125014899993e-11])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_gga_x_pbe_erf_gws_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_gga_x_pbe_erf_gws", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-2.435785486069671e-04, 0.000000000000000e+00, -2.427617806891425e-04, -9.126962046755697e-04, 0.000000000000000e+00, -9.099237530941455e-04, -2.595116472005974e-02, 0.000000000000000e+00, -2.588908145308253e-02, -3.800106052616468e-02, 0.000000000000000e+00, -2.732905507939096e-249, -2.155109720774574e-08, 0.000000000000000e+00, 0.000000000000000e+00, -1.630869911974824e-225, 0.000000000000000e+00, -8.079594235746066e-229, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
