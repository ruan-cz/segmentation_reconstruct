$fn = 64;
difference() {
  union() {
    translate([30.1625003, -4.38692522e-08, -3.85220809e-08]) rotate(a=89.9999999, v=[-1.26581902e-09, 1, 0]) cylinder(h=11.9379981, r=25.4, center=false);
    intersection() {
      translate([42.8624992, -2.77933519e-08, -2.06189647e-08]) rotate(a=90.0000001, v=[1.26581902e-09, -1, 0]) cylinder(h=0.762872211, r1=24.6380001, r2=25.4008713, center=false);
      translate([42.8624992, -2.77933519e-08, -2.06189647e-08]) rotate(a=90.0000001, v=[1.26581902e-09, -1, 0]) cylinder(h=0.762872211, r=25.4, center=false);
    }
    translate([43.6157885, -2.6839824e-08, -1.95570571e-08]) rotate(a=89.9999999, v=[-1.26581902e-09, 1, 0]) cylinder(h=23.884715, r=7.9375, center=false);
    translate([19.7485008, -5.70514909e-08, -5.32026366e-08]) rotate(a=89.9999999, v=[-1.26581902e-09, 1, 0]) cylinder(h=9.66071033, r=7.93750001, center=false);
    intersection() {
      translate([18.9864998, -5.80160462e-08, -5.4276825e-08]) rotate(a=89.9999999, v=[-1.26581902e-09, 1, 0]) cylinder(h=0.762872218, r1=7.17550012, r2=7.9383712, center=false);
      translate([18.9864998, -5.80160462e-08, -5.4276825e-08]) rotate(a=89.9999999, v=[-1.26581902e-09, 1, 0]) cylinder(h=0.762872218, r=7.93750001, center=false);
    }
    intersection() {
      translate([68.262497, 4.3584484e-09, 1.51872672e-08]) rotate(a=90.0000001, v=[1.26581902e-09, -1, 0]) cylinder(h=0.762864589, r1=7.17550012, r2=7.93837121, center=false);
      translate([68.262497, 4.3584484e-09, 1.51872672e-08]) rotate(a=90.0000001, v=[1.26581902e-09, -1, 0]) cylinder(h=0.762864589, r=7.9375, center=false);
    }
    difference() {
      translate([30.1712123, -4.38582244e-08, -3.85097996e-08]) rotate(a=90.0000001, v=[1.26581902e-09, -1, 0]) cylinder(h=0.770713209, r=8.69950133, center=false);
      translate([29.4004991, -4.48338078e-08, -3.95962696e-08]) rotate(a=90.0000001, v=[1.26581902e-09, -1, 0]) rotate_extrude(convexity=10) translate([8.69950133, 0, 0]) circle(r=0.762001328);
    }
    difference() {
      translate([43.6245011, -2.68287955e-08, -1.95447751e-08]) rotate(a=90.0000001, v=[1.26581902e-09, -1, 0]) cylinder(h=0.770713949, r=8.69950181, center=false);
      translate([43.6245011, -2.68287955e-08, -1.95447751e-08]) rotate(a=90.0000001, v=[1.26581902e-09, -1, 0]) rotate_extrude(convexity=10) translate([8.69950181, 0, 0]) circle(r=0.762001807);
    }
  }
  union() {
    translate([36.5116295, 16.497784, -9.52499991]) rotate(a=89.9999991, v=[-2.69373905e-09, 1, 0]) cylinder(h=6.39442846, r=5.55624999, center=false);
    translate([36.5116295, 2.41315936e-08, 19.05]) rotate(a=90, v=[-5.59897419e-09, 1, 0]) cylinder(h=6.39442837, r=5.55624995, center=false);
    translate([36.5116295, -16.497784, -9.5249999]) rotate(a=89.9999989, v=[9.98887739e-09, 1, -0]) cylinder(h=6.39442833, r=5.55625001, center=false);
    translate([30.1189418, -1.16608997e-08, 19.05]) rotate(a=90, v=[-5.59897419e-09, 1, 0]) cylinder(h=6.39443017, r=3.37820005, center=false);
    translate([36.513372, -16.497784, -9.5249999]) rotate(a=90.0000011, v=[-9.98887739e-09, -1, 0]) cylinder(h=6.3944302, r=3.37820004, center=false);
    translate([30.1189419, 16.4977839, -9.52500001]) rotate(a=89.9999991, v=[-2.69373905e-09, 1, 0]) cylinder(h=6.39443009, r=3.37819997, center=false);
  }
}
