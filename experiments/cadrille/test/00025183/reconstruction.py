import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-10))
w1=cq.Workplane('ZX',origin=(0,66,0))
r=w0.sketch().segment((-44,-3),(-37,-13)).segment((-37,-16)).segment((7,-44)).segment((26,2)).segment((8,31)).segment((-10,35)).segment((-31,34)).close().assemble().finalize().extrude(110).union(w1.sketch().segment((-100,-79),(-10,-78.5)).segment((-11,45)).segment((-17,60)).segment((-17,78.5)).segment((-70,78.5)).segment((-69,45)).segment((-100,45)).close().assemble().reset().face(w1.sketch().segment((-70,-43),(-69,-43)).segment((-19,-17)).segment((-69,7)).segment((-70,6)).close().assemble(),mode='s').finalize().extrude(-132.5)).union(w1.workplane(offset=-10/2).moveTo(97.5,-28.5).box(5,3.5,6))
