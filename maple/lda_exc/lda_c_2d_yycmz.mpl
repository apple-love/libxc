(*
 Copyright (C) 2017 M.A.L. Marques
               2021 Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*)

(* type: lda_exc *)

$define xc_dimensions_2d

yymz_aa := [ -0.1912,     0.117331,    0.0234188 ]:
yymz_bb := [  0.0863136, -0.03051,   -0.037093  ]:
yymz_cc := [  0.0387, -7.66765e-3,  0.0163618 ]:
yymz_ee := [  0.9308,     0.383,      1.3825  ]:
yymz_ff := [ -0.093,    0,         0       ]:
yymz_gg := [  0.2948,    0.08363,  0       ]:
yymz_hh := [  0.0367,   0.00927,    2.236  ]:

yymz_ax_0p := (rs) -> -4*sqrt(2)/(3*Pi*rs):
yymz_ax_1p := (rs) -> yymz_ax_0p(rs)*sqrt(2):
yymz_beta := 1.2409:

yymz_dd := [seq(-yymz_aa[i]*yymz_hh[i], i=1..3)]:

yymz_alpha := (i, rs) -> yymz_aa[i]
  + (yymz_bb[i]*rs + yymz_cc[i]*rs^2 + yymz_dd[i]*rs^3)
  * log(1 + 1/(yymz_ee[i]*rs + yymz_ff[i]*rs^1.5 + yymz_gg[i]*rs^2 + yymz_hh[i]*rs^3)):

ec_yymz_0p := (rs) -> yymz_alpha(1, rs):

ec_yymz_1p := (rs) -> (exp(-yymz_beta*rs) - 1)*(yymz_ax_1p(rs)-179/128*yymz_ax_0p(rs)) + yymz_alpha(1 ,rs) + yymz_alpha(2 ,rs) + yymz_alpha(3 ,rs):



f_ec_yymz := (rs,p) -> ec_yymz_0p(rs) + ( 2*f_zeta_2d(p) - 2 ) / ( 2^1.5 - 2 ) * ( ec_yymz_1p(rs) - ec_yymz_0p(rs) ):

f := (rs, p) -> f_ec_yymz(rs, p):
