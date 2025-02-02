
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_hyb_mgga_x_pi_m06_2x_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_mgga_x_pi_m06_2x", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-8.203020400537375e-01, -5.854771516500956e-01, -1.941915588327710e-01, -7.343976645884165e-02, -3.753907762824821e-02, -1.110658929684426e-02, -2.078064087193029e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_hyb_mgga_x_pi_m06_2x_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_mgga_x_pi_m06_2x", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-9.643943246297256e-01, -9.656960354009211e-01, -7.845961719054503e-01, -7.853329193163532e-01, -2.462432371006888e-01, -2.448872740579751e-01, -1.005456223472040e-01, -1.405571225016309e-02, -2.618302345272364e-02, -4.491306020539246e-04, -1.486231953665724e-02, -1.466626298487951e-02, -2.999986884881379e-04, -2.132710639860884e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_mgga_x_pi_m06_2x_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_mgga_x_pi_m06_2x", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-1.166478591377459e-04, 0.000000000000000e+00, -1.162340755698747e-04, -4.608454431614629e-04, 0.000000000000000e+00, -4.594745718171001e-04, -3.477621899078236e-02, 0.000000000000000e+00, -3.484337335779292e-02, -1.812818127365593e+00, 0.000000000000000e+00, -1.499553837755308e-01, -3.156730625668062e+01, 0.000000000000000e+00, -9.616974366253112e-01, -1.527736207783922e-01, 0.000000000000000e+00, -1.422794942210146e-01, -7.000849062695084e-01, 0.000000000000000e+00, -1.002097990998567e+00])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_hyb_mgga_x_pi_m06_2x_Li_2_vtau():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("hyb_mgga_x_pi_m06_2x", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vtau"].flatten()
    ref_tgt = numpy.asarray([-8.654630555234646e-03, -8.597700798122896e-03, 1.342521422725098e-02, 1.342848936687474e-02, 1.082704287288202e-02, 1.068197026819897e-02, 1.799047349231590e-01, -8.969473168522393e-06, -7.906722319868734e-02, -1.839925914929798e-09, -4.464160744807328e-09, -9.680042774899000e-06, -2.503174880814864e-20, -2.052734574168772e-10])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
