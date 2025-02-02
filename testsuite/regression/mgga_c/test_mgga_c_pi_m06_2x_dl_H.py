
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_mgga_c_pi_m06_2x_dl_H_2_zk():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x_dl", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-3.419431818105484e-11, -1.672522184351445e-11, -1.103548176305853e-11, -3.118246406476779e-11, 2.402100354965709e-09])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_mgga_c_pi_m06_2x_dl_H_2_vrho():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x_dl", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-2.143121483069717e-02, -3.979873301419991e-01, -2.864544247982306e-02, -3.315649497661535e-01, -1.847233893384785e-02, -2.030145754457636e-01, 1.669357844257479e-03, -2.551082679129344e-02, -2.465919786232699e-03, 2.048701753069276e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_mgga_c_pi_m06_2x_dl_H_2_vsigma():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x_dl", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([8.766051053146338e-01, 0.000000000000000e+00, 2.587006918739354e+17, 3.548138486679101e-02, 0.000000000000000e+00, 1.927202951071599e+17, 1.075796301549852e-01, 0.000000000000000e+00, 9.355839955255443e+16, -5.010742629657029e-01, 0.000000000000000e+00, 7.874625108833993e+15, 5.254569542452064e+03, 0.000000000000000e+00, -4.722317536666695e+09])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_mgga_c_pi_m06_2x_dl_H_2_vtau():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x_dl", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vtau"].flatten()
    ref_tgt = numpy.asarray([-2.090689677121845e+00, 1.680088392444461e+06, -6.100276595553100e-02, 1.245035669670202e+06, -3.700965218691080e-02, 5.599166003277756e+05, 3.283226822306052e-03, -1.403084256745406e+04, -3.599892242000485e-03, 1.385964672985675e-02])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
