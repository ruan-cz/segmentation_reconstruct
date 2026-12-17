// Transform normalized CSG to the source mesh coordinate frame.
translate([0.0, 0.0, 0.0]) scale([0.9999999936141154, 0.9999999936141154, 0.9999999936141154]) {
  $fn = 64;
  difference() {
    translate([0, 0, 0]) rotate([0, -0, 0]) cube([0.546633542, 0.817575157, 0.18100448], center=true);
    union() {
      translate([-2.17762821e-10, -0.14146603, -0.0910022404]) rotate(a=0, v=[-0.195399944, 0.980723642, 0]) cylinder(h=0.182004481, r=0.15638787, center=false);
      translate([0.162904031, 0.327335571, -0.0910022504]) rotate(a=8.53773646e-07, v=[-0.996227146, -0.0867840626, 0]) cylinder(h=0.182004492, r=0.0380109408, center=false);
      translate([-0.162904032, 0.327335572, -0.0910022404]) rotate(a=0, v=[0.415078006, 0.909785826, -0]) cylinder(h=0.182004483, r=0.0380109407, center=false);
      translate([0.260935502, -0.322247585, -0.0905170332]) rotate(a=0.0605608365, v=[0.917173068, -0.398489101, 0]) cylinder(h=0.181049921, r=0.0742314218, center=false);
    }
  }
}
