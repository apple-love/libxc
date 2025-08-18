
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_gga_xc_dlb97_H_2_zk():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_xc_dlb97", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-6.418424768560497e-01, -5.689165374589170e-01, -3.861106324131447e-01, -1.913040785194356e-01, -1.103587426452095e-02])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_gga_xc_dlb97_H_2_vrho():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_xc_dlb97", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-8.812691753266256e-01, -2.732111638319151e-01, -6.060013366752175e-01, -1.916699830537831e-01, -3.110221788379247e-01, -4.343269548382779e-02, -1.509216014416113e-01, 3.672035173218321e-01, -1.480155033986809e-02, 4.265400933024118e-02])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_gga_xc_dlb97_H_2_vsigma():
    # Prepare the input
    inp = test_data["H"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_xc_dlb97", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([4.524784629548704e-01, 0.000000000000000e+00, 1.531115965824921e+21, -7.513903490575966e-02, 0.000000000000000e+00, 1.384281537980812e+21, -4.579778716892704e-01, 0.000000000000000e+00, 9.610319795441340e+20, -1.199270220926248e+01, 0.000000000000000e+00, 7.319124463956353e+19, -1.934089570361001e+01, 0.000000000000000e+00, 1.111127843486066e+13])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
