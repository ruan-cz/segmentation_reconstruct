$fn = 64;
difference() {
  union() {
    translate([30.1625003, -4.3867665e-08, -3.85249817e-08]) rotate(a=89.9999999, v=[-1.26575956e-09, 1, 0]) cylinder(h=11.9379981, r=25.4, center=false);
    intersection() {
      translate([42.8624992, -2.77925198e-08, -2.0620599e-08]) rotate(a=90.0000001, v=[1.26575956e-09, -1, 0]) cylinder(h=0.762872211, r1=24.6380001, r2=25.4008713, center=false);
      translate([42.8624992, -2.77925198e-08, -2.0620599e-08]) rotate(a=90.0000001, v=[1.26575956e-09, -1, 0]) cylinder(h=0.762872211, r=25.4, center=false);
    }
    translate([43.6157885, -2.68390367e-08, -1.95586163e-08]) rotate(a=89.9999999, v=[-1.26575956e-09, 1, 0]) cylinder(h=23.884715, r=7.9375, center=false);
    translate([19.7485008, -5.70492844e-08, -5.32065759e-08]) rotate(a=89.9999999, v=[-1.26575956e-09, 1, 0]) cylinder(h=9.66071033, r=7.93750001, center=false);
    intersection() {
      translate([18.9864998, -5.80137944e-08, -5.42808404e-08]) rotate(a=89.9999999, v=[-1.26575956e-09, 1, 0]) cylinder(h=0.762872218, r1=7.17550012, r2=7.9383712, center=false);
      translate([18.9864998, -5.80137944e-08, -5.42808404e-08]) rotate(a=89.9999999, v=[-1.26575956e-09, 1, 0]) cylinder(h=0.762872218, r=7.93750001, center=false);
    }
    intersection() {
      translate([68.262497, 4.35777009e-09, 1.51881659e-08]) rotate(a=90.0000001, v=[1.26575956e-09, -1, 0]) cylinder(h=0.762864589, r1=7.17550012, r2=7.93837121, center=false);
      translate([68.262497, 4.35777009e-09, 1.51881659e-08]) rotate(a=90.0000001, v=[1.26575956e-09, -1, 0]) cylinder(h=0.762864589, r=7.9375, center=false);
    }
    difference() {
      translate([30.1712123, -4.38566377e-08, -3.85126995e-08]) rotate(a=90.0000001, v=[1.26575956e-09, -1, 0]) cylinder(h=0.770713209, r=8.69950133, center=false);
      translate([29.4004991, -4.48321753e-08, -3.95992464e-08]) rotate(a=90.0000001, v=[1.26575956e-09, -1, 0]) rotate_extrude(convexity=10) translate([8.69950133, 0, 0]) circle(r=0.762001328);
    }
    difference() {
      translate([43.6245011, -2.68280087e-08, -1.95463334e-08]) rotate(a=90.0000001, v=[1.26575956e-09, -1, 0]) cylinder(h=0.770713949, r=8.69950181, center=false);
      translate([43.6245011, -2.68280087e-08, -1.95463334e-08]) rotate(a=90.0000001, v=[1.26575956e-09, -1, 0]) rotate_extrude(convexity=10) translate([8.69950181, 0, 0]) circle(r=0.762001807);
    }
  }
  union() {
    translate([36.5116295, 16.497784, -9.52499991]) rotate(a=89.9999991, v=[-2.69247248e-09, 1, 0]) cylinder(h=6.39442846, r=5.55624999, center=false);
    translate([36.5116295, 2.40869853e-08, 19.05]) rotate(a=90, v=[-5.59468467e-09, 1, 0]) cylinder(h=6.39442837, r=5.55624995, center=false);
    translate([36.5116295, -16.497784, -9.5249999]) rotate(a=89.9999989, v=[9.98101939e-09, 1, -0]) cylinder(h=6.39442833, r=5.55625001, center=false);
    translate([30.1189418, -1.16780864e-08, 19.05]) rotate(a=90, v=[-5.59468467e-09, 1, 0]) cylinder(h=6.39443016, r=3.37820005, center=false);
    translate([30.1189418, -16.497784, -9.52500002]) rotate(a=89.9999989, v=[9.98101939e-09, 1, -0]) cylinder(h=6.3944302, r=3.37820004, center=false);
    translate([30.1189419, 16.4977839, -9.52500001]) rotate(a=89.9999991, v=[-2.69247248e-09, 1, 0]) cylinder(h=6.39443009, r=3.37819997, center=false);
  }
}
