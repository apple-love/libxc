
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_gga_c_bkl1_H_2_zk():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_c_bkl1", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-3.008610678429423e-02, -3.733075868138383e-03, -6.621296691270290e-04, -4.594981856748809e-06, -5.966317067132576e-12])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_gga_c_bkl1_H_2_vrho():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_c_bkl1", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-3.921490888757599e-02, 1.184907476980908e+01, -1.697943703656452e-02, 6.953446567686100e+01, -3.706818220425318e-03, 8.124829241238634e+00, -2.881288819832351e-05, 1.065548745858214e-02, -3.882301815097411e-11, 2.732951425929442e-10])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_gga_c_bkl1_H_2_vsigma():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_c_bkl1", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([9.033678606560532e-02, 1.806735721312106e-01, 9.033678606560532e-02, 6.175576692402632e-03, 1.235115338480526e-02, 6.175576692402632e-03, 6.691141470604683e-03, 1.338228294120937e-02, 6.691141470604683e-03, 2.726511548980434e-03, 5.453023097960868e-03, 2.726511548980434e-03, 2.542644154562561e-05, 5.085288309125122e-05, 2.542644154562561e-05])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
