$fn = 64;
difference() {
  union() {
    translate([-2.14009798e-08, -7.89427961e-10, -2.42128451e-08]) rotate(a=0, v=[1, 0, 0]) cylinder(h=47, r=31.75, center=false);
    intersection() {
      translate([-4.81602146e-08, -1.89895619e-08, 50.0000006]) rotate(a=180, v=[1, 0, 0]) cylinder(h=3.00155024, r1=28.7499995, r2=31.7515497, center=false);
      translate([-4.81602146e-08, -1.89895619e-08, 50.0000006]) rotate(a=180, v=[1, 0, 0]) cylinder(h=3.00155024, r=31.75, center=false);
    }
    translate([1.77745378e-08, 2.58555666e-08, -73.199997]) rotate(a=0, v=[1, 0, 0]) cylinder(h=73.199997, r=22.225, center=false);
    intersection() {
      translate([1.93800925e-08, 2.69475751e-08, -76.1999981]) rotate(a=0, v=[1, 0, 0]) cylinder(h=3.00155146, r1=19.2250009, r2=22.2265519, center=false);
      translate([1.93800925e-08, 2.69475751e-08, -76.1999981]) rotate(a=0, v=[1, 0, 0]) cylinder(h=3.00155146, r=22.225, center=false);
    }
  }
  union() {
    translate([-31.8274451, 1.22810818e-06, 25.0000008]) rotate(a=90.0000015, v=[9.45652459e-10, 1, -0]) cylinder(h=63.6548908, r=3.39999949, center=false);
    translate([3.35698121e-06, -31.827445, 24.9999997]) rotate(a=90, v=[-1, -1.05474305e-07, 0]) cylinder(h=63.6548901, r=3.39999948, center=false);
  }
}
