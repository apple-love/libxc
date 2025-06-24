
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_gga_c_bkl1_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_c_bkl1", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-1.950675560373340e-02, -8.788577601909375e-03, -1.141323596159649e-04, -6.772543386575351e-03, -5.611058163021432e-05, -1.949915099178079e-10, -7.968885967768458e-18])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_gga_c_bkl1_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_c_bkl1", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-7.066071948633830e-02, -7.060703282641451e-02, -3.962233240238013e-02, -3.959578888440216e-02, -6.971253557902393e-04, -6.973604353189505e-04, -2.232444831159504e-02, -8.990733207201824e-03, -3.427927971155070e-04, 2.033831576609080e-02, -1.262450087083821e-09, -1.268791161450799e-09, -3.169258475446690e-17, -3.936331512480185e-17])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_gga_c_bkl1_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_c_bkl1", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([4.382408543882474e-05, 8.764817087764947e-05, 4.382408543882474e-05, 8.146369230788610e-05, 1.629273846157722e-04, 8.146369230788610e-05, 1.422654737452740e-04, 2.845309474905481e-04, 1.422654737452740e-04, 7.306938232593867e+00, 1.461387646518773e+01, 7.306938232593867e+00, 6.249133821701880e-01, 1.249826764340376e+00, 6.249133821701880e-01, 4.303248196908854e-06, 8.606496393817708e-06, 4.303248196908854e-06, 4.114030862478862e-08, 8.228061724957723e-08, 4.114030862478862e-08])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
