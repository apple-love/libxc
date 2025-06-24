
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_mgga_c_pi_m06_2x_dl_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x_dl", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-5.537789027361528e-02, -4.120005939930138e-02, -6.049988508587470e-03, -7.849093488004832e-04, 8.416513374186014e-10, -2.640766567345444e-03, -1.355081333332286e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_mgga_c_pi_m06_2x_dl_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x_dl", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-1.284225349212078e-01, -1.281099222359332e-01, -1.127669896910173e-01, -1.124991315743200e-01, -2.185896218761212e-02, -2.240133817042032e-02, -1.645533632643644e-02, -9.529367844330560e-04, 2.552959422755669e-03, 1.738759525309381e-03, -6.766541456319549e-03, -5.292030567937148e-03, -2.442798899500558e-04, -1.296498300074699e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_mgga_c_pi_m06_2x_dl_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x_dl", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([2.209027382215040e-04, 0.000000000000000e+00, 2.203230226835702e-04, 6.288202987518397e-04, 0.000000000000000e+00, 6.274236649272637e-04, 2.464919684755742e-03, 0.000000000000000e+00, 2.326831657646561e-03, 2.018176713167036e+01, 0.000000000000000e+00, 1.268022907316250e+02, -1.489725819581432e+01, 0.000000000000000e+00, 5.524632383225897e+05, 2.824439349648931e+00, 0.000000000000000e+00, 1.200081751545649e+02, 1.369108774556334e+01, 0.000000000000000e+00, 2.603669249739903e+06])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_mgga_c_pi_m06_2x_dl_Li_2_vtau():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("mgga_c_pi_m06_2x_dl", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vtau"].flatten()
    ref_tgt = numpy.asarray([-8.711478238139010e-03, -8.729506900819197e-03, -7.620475768256435e-03, -7.651755175099929e-03, 1.818882615240256e-03, 1.966311792155985e-03, -7.378710511492316e-01, -1.694771741423433e-03, 3.562644451354627e-02, -2.253838377852350e-04, -9.741718296577290e-07, -1.748852595106107e-03, -8.244134103083799e-15, -1.135804835991850e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
