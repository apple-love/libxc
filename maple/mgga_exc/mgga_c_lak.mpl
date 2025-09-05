(*
 Copyright (C) 2025 Timo Lebeda

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*)

(* type: mgga_exc *)

$define lda_c_pw_params
$define lda_c_pw_modified_params
$include "lda_c_pw.mpl"
$include "mgga_x_lak.mpl"

(* parameters from page 4 of SI *)
lak_mu_a = -lak_mu_ax/2:
lak_b1c := 0.0468:
lak_b2c := 0.205601:
lak_chi_zero := 1.55344:
lak_b3c := 2.85:
lak_ac := 10:
mgamma := 0.031090690869654897:      (*  (1 - log(2))/Pi^2  *)
const_Ax := -0.7385587663820223:     (* -3/4 * (3/pi)^(1/3) *)
const_Ac := RS_FACTOR * const_Ax:
const_Cs0 := -1.0782073936365606:    (* -16π(3π^2)^(1/3)*2.568/(3000μ)  with μ=10/81, see page 10 of SI *)

(* SI eq 12 *)
lak_ec_rszta := (rs, z, xt, a) -> lak_e0(rs,z, XT2S*xt) + (1-lak_fc(rs,a)) * (lak_e1(rs,z,tt(rs, z, xt)) - lak_e0(rs,z, XT2S*xt)) * lak_gnum(XT2S*xt):

(* SI eq 13 *)
lak_e0 := (rs, z, s) -> (lak_eclda0(rs) + lak_H0(rs, s))*lak_Gc(z):

(* SI eq 14 *)
lak_eclda0 := rs -> -lak_b1c / (1 + lak_b2c*rs):

(* SI eq 15 (&16) *)
lak_H0 := (rs, s) -> lak_b1c*log(1 + (exp(-lak_eclda0(rs)/lak_b1c) - 1)*(1 - lak_g1(lak_chi_zero*s^2))):

(* SI eq 17 (&18) *)
lak_G_cnst := 2.3631:
lak_Gc := z -> (1 - lak_G_cnst*(2^(1/3) - 1)*f_zeta(z))*(1 - z^12):

(* SI eq 19. This term has poor behavior around a=0, so we have to do a series expansion *)
lak_fc0 := x -> 2/Pi * arctan(Pi/2 * x):
lak_fc_taylor := x -> eval(convert(eval(series(lak_fc0(b),b=0,9),csgn=-1),polynom),b=x):
lak_fc_piecewise := x -> my_piecewise3(x <= DBL_EPSILON, lak_fc_taylor(x), lak_fc0(m_max(x,DBL_EPSILON))):
lak_fc := (rs, a) -> lak_fc_piecewise(lak_fcGE2(rs) * lak_at(rs,a)):

(* SI eq 20 *)
lak_at := (rs, a) -> (a-1)/(rs*a):

(* SI eq 21 *)
lak_fcGE2 := rs -> lak_beta_at(rs) / (f_pw(rs,0)-lak_eclda0(rs)):

(* SI eq 22 *)
lak_beta_at := rs -> -const_Ac * lak_mu_ac(rs):

(* SI eq 23 *)
lak_mu_ac := rs -> lak_Cma(rs)*lak_mu_a - lak_mu_ax:

(* SI eq 24 *)
lak_e1 := (rs, z, t) -> f_pw(rs, z) + lak_H1(rs, z, t):

(* SI eq 25 (&26-28) *)
lak_H1 := (rs, z, t) -> my_piecewise3(lak_beta_t(rs) >=0, lak_H1p(rs,z,t), lak_H1m(rs,z,t) ):

(* SI eq 29 (&30) *)
(* Ac/ct(zeta=0) = -3/Pi^2 / mphi(0)^2 with mphi(0)=2^(1/3) *)
lak_beta_t := rs -> -3/Pi^2 / mphi(0)^2 * lak_mu_sc(rs):

(* SI eq 31 (&32) *)
lak_mu_sc := rs -> MU_GE * (lak_Cma(rs)*(1+6*lak_mu_a) - (1+6*lak_mu_ax)):

(* SI eq 33 *)
lak_H1p := (rs, z, t) -> mgamma*mphi(z)^3*log(1 + lak_w1(rs,z) * (1 - lak_g1(A(rs,z)*t^2)) * (1 - lak_g2(A(rs,z)*t^2) + lak_g3(lak_ac*A(rs,z)*t^2)) ):

(* SI eq 34 *)
lak_H1m := (rs, z, t) -> mgamma*mphi(z)^3*log(1 + lak_w1(rs,z) * (1 - lak_g1(-A(rs,z)*t^2)) * (1 - lak_g2(A(rs,z)*t^2) - lak_g3(-(lak_w1(rs,z)+lak_b3c) * A(rs,z)*t^2)) ):

(* SI eq 36 (&35) *)
lak_w1 := (rs, z) -> exp(-f_pw(rs, z)/(mgamma*mphi(z)^3)) - 1:

(* SI eq 37 *)
lak_g1 := x -> (1 + 4*x)^(-1/4):

(* SI eq 38 *)
lak_g2 := x -> (1 + x^2)^(-1):

(* SI eq 39 (&40) *)
lak_g3 := x -> (1 + x)^(-1):

(* SI eq 41 *)
A := (rs, z) -> lak_beta_t(rs) / (mgamma*lak_w1(rs,z)):

(* SI eq 62 *)
lak_Cma := rs -> const_Cs0 * (1 + 0.1*rs^0.65) / ( (1 + 0.065*rs^0.9)*(1 + 0.03*rs^1.2) ):

(* Build the functional *)
lak_alpha := (z, xt, ts0, ts1) -> (t_total(z, ts0, ts1) - xt^2/8)/(K_FACTOR_C*t_total(z, 1, 1)):
lak_ec := (rs, z, xt, xs0, xs1, ts0, ts1) -> lak_ec_rszta(rs, z, xt, lak_alpha(z,xt,ts0,ts1)):
f := (rs, z, xt, xs0, xs1, us0, us1, ts0, ts1) -> lak_ec(rs, z, xt, xs0, xs1, ts0, ts1):
