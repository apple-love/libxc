
import pylibxc
import pytest
import numpy
from pylibxc.example_densities import test_data


def test_gga_xc_dlb97_Li_2_zk():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_xc_dlb97", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["zk"].flatten()
    ref_tgt = numpy.asarray([-1.855954126624644e+00, -1.369718922811189e+00, -4.725511772791074e-01, -1.375701317998771e-01, -9.645336371574088e-02, -1.193342001813564e-02, -1.843398900507980e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-08


def test_gga_xc_dlb97_Li_2_vrho():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_xc_dlb97", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vrho"].flatten()
    ref_tgt = numpy.asarray([-2.105252414581467e+00, -2.107063373265302e+00, -1.401979175708451e+00, -1.402902629705193e+00, -3.874628674335994e-01, -3.884123228367099e-01, -1.626305339392381e-01, 6.839651810368986e-01, -5.497525981161915e-02, 4.298798181715085e-01, -1.773206332118777e-02, -1.670249288741342e-02, -5.258024258000598e-04, 5.214126069004518e-04])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05


def test_gga_xc_dlb97_Li_2_vsigma():
    # Prepare the input
    inp = test_data["Li"]

    # Get the functional
    feval = pylibxc.LibXCFunctional("gga_xc_dlb97", 2)

    # Evaluate the data
    out = feval.compute(inp, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)
    tgt = out["vsigma"].flatten()
    ref_tgt = numpy.asarray([-6.480671742732264e-04, 0.000000000000000e+00, -6.462775411916921e-04, -2.292412498268408e-03, 0.000000000000000e+00, -2.287228901061503e-03, -1.305526945340284e-01, 0.000000000000000e+00, -1.299580673416057e-01, -1.256916939247106e+01, 0.000000000000000e+00, 9.275104380583437e+00, -1.650641126139503e+02, 0.000000000000000e+00, 1.176856422290747e+03, -8.623493988359687e-01, 0.000000000000000e+00, -7.897741612317729e-01, -4.313884082027247e+00, 0.000000000000000e+00, -3.336301031473356e+00])
    error = numpy.max(numpy.abs(tgt-ref_tgt))/(1.0+numpy.max([numpy.abs(tgt), numpy.abs(ref_tgt)]))
    assert error < 5e-05
