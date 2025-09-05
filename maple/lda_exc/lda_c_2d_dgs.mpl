(*
 Copyright (C) 2017 M.A.L. Marques
               2021 Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*)

(* type: lda_exc *)
(* prefix:
  lda_c_2d_doubleGateScreened_params *params;

  assert(p->params != NULL);
  params = (lda_c_2d_doubleGateScreened_params * )(p->params);
*)

$define xc_dimensions_2d

d := params_a_dgate:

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


(* start defining double gate screened(dgs) LDA  *)

Ag1 := 87:
Bg1 := 0.494:
Ag2 := 106:
Bg2 := 0.69:
Ag3 := 40.6:
Bg3 := 0.355:
Ag4 := 0:
Bg4 := 0.0575:
Bg5 := 4e-5:
Ag2b := 0.11:
Bg2b := -0.089:
Bg3a := -0.5*Bg5:
C1 := 245:

g_2b := (rs) -> Ag2b/(rs+C1)+Bg2b/rs:
g_3a := (rs) -> Bg3a/rs:
g_1 := (rs) -> Ag1/(rs+C1)+Bg1/rs:
g_2 := (rs) -> Ag2/(rs+C1)+Bg2/rs:
g_3 := (rs) -> Ag3/(rs+C1)+Bg3/rs:
g_4 := (rs) -> Ag4/(rs+C1)+Bg4/rs:
g_5 := (rs) -> Bg5/rs:


ec_dgs_yymz_0p := (rs) -> ( ec_yymz_0p(rs)*(1+g_1(rs)*rs/d) + g_2b(rs)*(rs/d)^2 + g_3a(rs)*log(rs/d+1)*(rs/d)^3 ) / ( 1 + g_1(rs)*rs/d + g_2(rs)*(rs/d)^2 + g_3(rs)*(rs/d)^3 + g_4(rs)*(rs/d)^4 + g_5(rs)*(rs/d)^5 ):


Ah2b := -0.46:
Bh2b := -0.0378:
Ah3b := 0.021:
Ah1 := 1.06:
Bh1 := 1.9:
Ah2 := 0.13:
Bh2 := 2.38:
Ah3 := 0.5:
Bh3 := 2.77:
Ah4 := 0:
Bh4 := 0:
Ah5 := 0:
Bh5 := 0.75:
Bh6 := -4.1:

h_2b := (rs) -> Ah2b*ec_yymz_1p(rs)+Bh2b/rs:
h_3b := (rs) -> Ah3b*ec_yymz_1p(rs):
h_1 := (rs) -> Ah1+Bh1/rs:
h_2 := (rs) -> Ah2+Bh2/rs:
h_3 := (rs) -> Ah3+Bh3/rs:
h_4 := (rs) -> Ah4+Bh4/rs:
h_5 := (rs) -> Ah5+Bh5/rs:
h_6 := (rs) -> Bh6*ec_yymz_1p(rs)/rs:

ec_dgs_yymz_1p := (rs) -> ( ec_yymz_1p(rs)*(1+h_1(rs)*rs/d) + h_2b(rs)*(rs/d)^2 + h_3b(rs)*(rs/d)^3 ) / ( 1 + h_1(rs)*rs/d + h_2(rs)*(rs/d)^2 + h_3(rs)*(rs/d)^3 + h_4(rs)*(rs/d)^4 + h_5(rs)*(rs/d)^5 + h_6(rs)*(rs/d)^6 ):

f_ec_dgs_yymz := (rs,p) -> ec_dgs_yymz_0p(rs) + ( 2*f_zeta_2d(p) - 2 ) / ( 2^1.5 - 2 ) * ( ec_dgs_yymz_1p(rs) - ec_dgs_yymz_0p(rs) ):


f := (rs, p) -> f_ec_dgs_yymz(rs, p):

