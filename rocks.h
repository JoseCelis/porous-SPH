//rocks.h -- static polyhedral obstacles (rocks) for sph.cpp.
//
//Everything about the rocks lives here: their shape, how many there are and
//where (rock_mode, rocks.csv or n_rocks), the geometry, and the hooks sph.cpp calls:
//  setup_rocks(dim, zheight, steps_per_frame, range) in initialize(): builds the rocks, writes rocks.txt
//  rock_grow(ts)                     in main():          the growth ramp at the start of a run
//  rock_force(r, r0, D, f, nearby)   in forces():        wall-style repulsion from the nearby rocks
//  for_each_rock_face(r, nearby, fn) in forces():        the nearest face of each nearby rock (no-slip drag)
//  rock_clamp(r, v, nearby)          in use_boundaries(): dissipative safety net, like the walls
//
//The box (periodic_x, min_image_x, wrap_x, wall_repulsion) comes from
//geometry.h. The fluid-dependent wall parameters (boundary_r0, boundary_D) and
//the frame interval stay in sph.cpp and are passed in as arguments.
#ifndef ROCKS_H
#define ROCKS_H

#include "geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

/******Static polyhedral obstacles (rocks)******/
//Convex polyhedra fixed in the fluid, treated exactly like the box walls:
//wall_repulsion() pushes particles off their faces in forces(), and
//use_boundaries() clamps anything that still gets inside (dissipative).
//
//Every rock is a copy of the template shape in rock_shape_file
//(rock_shape.csv), moved to its own centre, scaled by its own size factor and
//rotated. The template is the set of points p with  nhat_k.p <= d_k  for every
//face k; each row of the file is nx, ny, nz, d: an OUTWARD normal (any length,
//it is normalised) and the face's distance from the rock centre in metres at
//size 1. Any convex shape can be written this way.
//
//How many rocks, and where:
//  rock_mode  : file   -> one rock per row of rock_file (rocks.csv): centre,
//                         size and rotation. The number of rows is the
//                         number of rocks. Read at startup, so editing the
//                         file needs no rebuild.
//               random -> n_rocks rocks with random centre, size and
//                         orientation (seeded by rock_seed, so a run is
//                         reproducible), none overlapping another rock or
//                         a wall. See the rock_random_* settings.
//               bed    -> a packed bed of touching, partly merged grains (like
//                         a cemented sandstone) filling the whole box, floor
//                         to ceiling, built until its porosity reaches
//                         bed_porosity. sph.cpp sizes the box so the fluid
//                         fills the pores. See the bed_* settings.
//               none   -> no rocks.
//The final geometry is written to rocks.txt at startup; render_pyvista.py draws
//the rocks from that file.
enum class RockMode {
  none,
  file,
  random,
  bed
};
const RockMode rock_mode = RockMode::bed;
const char rock_file[] = "rocks.csv"; //file mode, read from the current directory like 000.data
const int n_rocks = 8; //random mode only

//the mode's name, for the startup message
inline const char *rock_mode_name(RockMode m) {
  switch(m) {
  case RockMode::none:
    return "none";
  case RockMode::file:
    return "file";
  case RockMode::random:
    return "random";
  case RockMode::bed:
    return "bed";
  }
  return "?";
}

const char rock_shape_file[] = "rock_shape.csv"; //template shape, read from the current directory
std::vector<std::array<double, 4>> rock_faces; //{nx, ny, nz, d} per face, filled by load_rock_shape()

//random mode settings
const unsigned int rock_seed = 8; //8 gives the most even bed porosity profile of seeds 1-8
const double rock_random_size[2] = {0.4, 0.8}; //size factor range
const double rock_random_z[2] = {0.0, 0.63}; //range for the rock centres' z (the pool is 0.63 deep)
//minimum clearance between two rocks, and between a rock and a wall. Keep it
//to a few particle spacings (s ~ 0.045 m), or the fluid cannot get through.
const double rock_min_gap = 0.10;

//bed mode settings. The grains are placed at random (rock_seed), one at a
//time, and each is kept only if
//  - its inscribed sphere does not overlap another grain's: grains may merge
//    a little (cemented contacts) but not pile into one lump;
//  - towards every other grain, and towards the y walls, the floor and the
//    ceiling, it
//    either touches/overlaps or leaves at least bed_min_gap. A throat
//    narrower than that holds less than about 3 particle layers: the fluid
//    could not flow through it, only get stuck in it.
//Placement stops once the porosity of the bed (the whole box) is down to
//bed_porosity, or after bed_max_tries grains.
//Real reservoir rock is ~0.10-0.35. Lower than ~0.35 is hard to reach with
//random placement, and every pore must still be a few particles wide.
const double bed_porosity = 0.35;
const double bed_size[2] = {1.0, 1.6}; //grain size factor range, 0.35-0.56 m across. Smaller grains jam the placement above 0.5 porosity
const double bed_min_gap = 0.12; //m, ~3.5 petroleum particle spacings (s ~ 0.036 m)
const int bed_max_tries = 300000;
const double bed_core = 0.6; //how close two grains' centres may come, in units of the sum of their inscribed radii
const int bed_snaps = 3; //how many times a grain may slide into contact before it is rejected
const double bed_grid = 0.02; //m, spacing of the points that measure the porosity

//000.data used to have fluid where the rocks sit, so the rocks grow from a
//point to full size over these steps and push the fluid aside gently instead
//of crushing every overlapping particle onto their surfaces at step 0. The bed
//is built with its fluid already in the pores, and a shrunk bed would let that
//fluid fall into the gaps, so it starts at full size.
const int rock_ramp_steps = (rock_mode == RockMode::bed) ? 0 : 5000;
double rock_scale = 1.0; //0..1, set each step in main()

//extra distance covered by each particle's list of nearby rocks (NearbyRocks).
//Larger means longer lists but fewer rebuilds; it does not change the results.
const double rock_list_skin = 0.05;

//one rock in world orientation, at full size: p is inside when
//  n[k].(p - c) <= d[k]  for every face k  (n unit and already rotated)
struct Rock {
  double c[3];
  std::vector<std::array<double, 3>> n;
  std::vector<double> d;
  double radius; //bounding radius about c, used to keep rocks apart
  double reach; //bounding radius of the rock grown by `range` (see setup_rocks): it acts on nothing beyond
};
std::vector<Rock> rocks; //filled by setup_rocks()

//Distance from r to rock R's surface (negative inside) and, in n_out, the
//outward unit normal of the face that sets it. For a convex polyhedron the
//largest plane distance is exact wherever the nearest feature is a face; near
//edges and corners it slightly underestimates, which only makes the push there
//a little stronger.
inline double rock_distance(const Rock &R, const double r[3], double n_out[3]) {
  double p[3] = {min_image_x(r[0] - R.c[0]), r[1] - R.c[1], r[2] - R.c[2]};
  double best = -1e300;
  n_out[0] = 0.0;
  n_out[1] = 0.0;
  n_out[2] = 1.0; //overwritten by the first face
  for(size_t k = 0; k < R.d.size(); k++) {
    double d = R.n[k][0] * p[0] + R.n[k][1] * p[1] + R.n[k][2] * p[2] - rock_scale * R.d[k];
    if(d > best) {
      best = d;
      n_out[0] = R.n[k][0];
      n_out[1] = R.n[k][1];
      n_out[2] = R.n[k][2];
    }
  }
  return best;
}

//Whether r is within distance rad of rock R's centre (minimum image in x). A
//cheap test that lets rock_force and rock_clamp skip the faces of far rocks;
//the small margin covers rounding in corner_radius.
inline bool rock_within(const Rock &R, const double r[3], double rad) {
  double p[3] = {min_image_x(r[0] - R.c[0]), r[1] - R.c[1], r[2] - R.c[2]};
  double lim = rad * (1.0 + 1e-9) + 1e-12;
  return p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= lim * lim;
}

//Reads the template shape from rock_shape_file into rock_faces: CSV rows
//nx, ny, nz, d. Lines starting with # and blank lines are skipped, and so is a
//header row (any row whose first field is not a number).
void load_rock_shape() {
  rock_faces.clear();
  std::ifstream file(rock_shape_file);
  if(!file.is_open()) {
    std::cerr << "load_rock_shape: could not open " << rock_shape_file << std::endl;
    exit(1);
  }
  std::string line;
  int lineno = 0;
  while(std::getline(file, line)) {
    lineno++;
    size_t first = line.find_first_not_of(" \t\r");
    if(first == std::string::npos || line[first] == '#') continue;
    for(size_t k = 0; k < line.size(); k++)
      if(line[k] == ',') line[k] = ' ';
    std::stringstream ss(line);
    std::array<double, 4> f;
    int nread = 0;
    while(nread < 4 && ss >> f[nread]) nread++;
    if(nread == 0) continue; //header row
    std::string extra;
    if(nread < 4 || ss >> extra) {
      std::cerr << "load_rock_shape: " << rock_shape_file << " line " << lineno << ": expected 4 numbers "
                << "(nx, ny, nz, d), got: " << line << std::endl;
      exit(1);
    }
    if(f[0] * f[0] + f[1] * f[1] + f[2] * f[2] < 1e-20) {
      std::cerr << "load_rock_shape: " << rock_shape_file << " line " << lineno << ": the normal is zero" << std::endl;
      exit(1);
    }
    if(f[3] <= 0.0) {
      std::cerr << "load_rock_shape: " << rock_shape_file << " line " << lineno
                << ": d must be > 0 (the rock centre must be inside every face)" << std::endl;
      exit(1);
    }
    rock_faces.push_back(f);
  }
  if(rock_faces.size() < 4) {
    std::cerr << "load_rock_shape: " << rock_shape_file << " has " << rock_faces.size()
              << " faces; a closed polyhedron needs at least 4" << std::endl;
    exit(1);
  }
  //The faces must close the shape: the rock is infinite along a direction u
  //exactly when no face points even partly along u (nhat_k.u <= 0 for all k).
  //If such a u exists, one also exists along an edge direction, i.e. along
  //n_a x n_b for some pair of faces, so testing every pair (both signs) is a
  //complete check. Sampling directions is not: it misses a shape that is open
  //along a single line, e.g. a column with no bottom face.
  const int nf = rock_faces.size();
  bool any_pair = false;
  for(int a = 0; a < nf; a++)
    for(int b = a + 1; b < nf; b++) {
      const std::array<double, 4> &A = rock_faces[a];
      const std::array<double, 4> &B = rock_faces[b];
      double c[3] = {A[1] * B[2] - A[2] * B[1], A[2] * B[0] - A[0] * B[2], A[0] * B[1] - A[1] * B[0]};
      double cn = sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
      if(cn < 1e-12) continue; //parallel faces: no edge direction
      any_pair = true;
      for(int sgn = -1; sgn <= 1; sgn += 2) {
        double u[3] = {sgn * c[0] / cn, sgn * c[1] / cn, sgn * c[2] / cn};
        double best = -1.0;
        for(int k = 0; k < nf; k++) {
          const std::array<double, 4> &f = rock_faces[k];
          double nn = sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
          best = std::max(best, (f[0] * u[0] + f[1] * u[1] + f[2] * u[2]) / nn);
        }
        if(best <= 1e-9) {
          std::cerr << "load_rock_shape: the faces in " << rock_shape_file << " do not close the shape: "
                    << "it is open towards (" << u[0] << ", " << u[1] << ", " << u[2] << ")" << std::endl;
          exit(1);
        }
      }
    }
  if(!any_pair) {
    std::cerr << "load_rock_shape: all faces in " << rock_shape_file << " are parallel; the shape is not closed" << std::endl;
    exit(1);
  }
}

//Corners of rock R with every face pushed out by offset, relative to its
//centre: the points where three face planes meet inside all the others.
inline std::vector<std::array<double, 3>> rock_corners(const Rock &R, double offset) {
  const int nf = R.d.size();
  std::vector<std::array<double, 3>> corners;
  for(int a = 0; a < nf; a++)
    for(int b = a + 1; b < nf; b++)
      for(int e = b + 1; e < nf; e++) {
        const double *A = R.n[a].data(), *B = R.n[b].data(), *E = R.n[e].data();
        //solve [A;B;E] x = [d_a;d_b;d_e] with Cramer's rule
        double det = A[0] * (B[1] * E[2] - B[2] * E[1]) - A[1] * (B[0] * E[2] - B[2] * E[0]) + A[2] * (B[0] * E[1] - B[1] * E[0]);
        if(fabs(det) < 1e-9) continue;
        double da = R.d[a] + offset, db = R.d[b] + offset, de = R.d[e] + offset;
        std::array<double, 3> x;
        x[0] = (da * (B[1] * E[2] - B[2] * E[1]) - A[1] * (db * E[2] - B[2] * de) + A[2] * (db * E[1] - B[1] * de)) / det;
        x[1] = (A[0] * (db * E[2] - B[2] * de) - da * (B[0] * E[2] - B[2] * E[0]) + A[2] * (B[0] * de - db * E[0])) / det;
        x[2] = (A[0] * (B[1] * de - db * E[1]) - A[1] * (B[0] * de - db * E[0]) + da * (B[0] * E[1] - B[1] * E[0])) / det;
        bool inside = true;
        for(int k = 0; k < nf && inside; k++)
          if(R.n[k][0] * x[0] + R.n[k][1] * x[1] + R.n[k][2] * x[2] > R.d[k] + offset + 1e-9) inside = false;
        if(inside) corners.push_back(x);
      }
  return corners;
}

//Bounding radius about c of the rock with every face pushed out by offset:
//its farthest corner.
//The shrunk rock of the growth ramp (d scaled by rock_scale <= 1) lies inside
//the full-size one, because every d > 0, so this bounds it as well.
inline double corner_radius(const Rock &R, double offset) {
  double rmax = 0.0;
  for(const std::array<double, 3> &x : rock_corners(R, offset))
    rmax = std::max(rmax, sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]));
  return rmax;
}

//Builds rock i from the template: rotation matrix Q (row-major), centre, size.
Rock make_rock(const double c[3], double size, const double Q[3][3]) {
  Rock R;
  const int nf = rock_faces.size();
  for(int j = 0; j < 3; j++) R.c[j] = c[j];
  R.n.resize(nf);
  R.d.resize(nf);
  for(int k = 0; k < nf; k++) {
    const double *f = rock_faces[k].data();
    double nn = sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    for(int j = 0; j < 3; j++)
      R.n[k][j] = (Q[j][0] * f[0] + Q[j][1] * f[1] + Q[j][2] * f[2]) / nn;
    R.d[k] = size * f[3];
  }
  R.radius = corner_radius(R, 0.0);
  R.reach = R.radius; //set properly by setup_rocks, which knows r0
  return R;
}

//rotation: yaw about z, then tilt about x
void yaw_tilt(double yaw_deg, double tilt_deg, double Q[3][3]) {
  double cy = cos(yaw_deg * M_PI / 180.0), sy = sin(yaw_deg * M_PI / 180.0);
  double ct = cos(tilt_deg * M_PI / 180.0), st = sin(tilt_deg * M_PI / 180.0);
  double Rz[3][3] = {{cy, -sy, 0}, {sy, cy, 0}, {0, 0, 1}};
  double Rx[3][3] = {{1, 0, 0}, {0, ct, -st}, {0, st, ct}};
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++) {
      Q[i][j] = 0.0;
      for(int k = 0; k < 3; k++) Q[i][j] += Rx[i][k] * Rz[k][j];
    }
}

//uniformly random rotation, from a random unit quaternion
void random_rotation(std::mt19937 &gen, double Q[3][3]) {
  std::normal_distribution<double> g(0.0, 1.0);
  double q[4], nq = 0.0;
  for(int i = 0; i < 4; i++) {
    q[i] = g(gen);
    nq += q[i] * q[i];
  }
  nq = sqrt(nq);
  double w = q[0] / nq, x = q[1] / nq, y = q[2] / nq, z = q[3] / nq;
  double M[3][3] = {
      {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
      {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
      {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
  memcpy(Q, M, sizeof(M));
}

//Inscribed radius: a sphere this size about the centre lies inside the rock.
inline double inner_radius(const Rock &R) {
  return *std::min_element(R.d.begin(), R.d.end());
}

//Approximate clearance between rocks A and B, given their corners (relative to
//their centres): the smallest rock_distance from a corner of one to the other,
//negative when they overlap. It can only come out too small (rock_distance
//underestimates near edges, and an edge-edge contact is only seen once a
//corner gets there), which errs on the side of rejecting a grain.
inline double rock_gap(const Rock &A, const std::vector<std::array<double, 3>> &corners_a,
                       const Rock &B, const std::vector<std::array<double, 3>> &corners_b) {
  double gap = 1e300, nr[3];
  for(const std::array<double, 3> &x : corners_a) {
    double p[3] = {A.c[0] + x[0], A.c[1] + x[1], A.c[2] + x[2]};
    gap = std::min(gap, rock_distance(B, p, nr));
  }
  for(const std::array<double, 3> &x : corners_b) {
    double p[3] = {B.c[0] + x[0], B.c[1] + x[1], B.c[2] + x[2]};
    gap = std::min(gap, rock_distance(A, p, nr));
  }
  return gap;
}

//Points on a regular grid over the bed (the box from the floor to z = top),
//marked solid as grains are added, so the porosity is known at every step.
struct BedGrid {
  int nx, ny, nz;
  double dim, gx, gy, gz;
  std::vector<char> solid;
  long n_solid = 0;
  BedGrid(double dim_, double top) : dim(dim_) {
    nx = ny = (int)ceil(2.0 * dim / bed_grid);
    nz = (int)ceil(top / bed_grid);
    gx = gy = 2.0 * dim / nx;
    gz = top / nz;
    solid.assign((size_t)nx * ny * nz, 0);
  }
  double porosity() const { return 1.0 - (double)n_solid / solid.size(); }
  void add(const Rock &R) {
    double nr[3];
    int x0 = (int)floor((R.c[0] - R.radius + dim) / gx), x1 = (int)floor((R.c[0] + R.radius + dim) / gx);
    int y0 = std::max(0, (int)floor((R.c[1] - R.radius + dim) / gy)), y1 = std::min(ny - 1, (int)floor((R.c[1] + R.radius + dim) / gy));
    int z0 = std::max(0, (int)floor((R.c[2] - R.radius) / gz)), z1 = std::min(nz - 1, (int)floor((R.c[2] + R.radius) / gz));
    if(!periodic_x) {
      x0 = std::max(0, x0);
      x1 = std::min(nx - 1, x1);
    }
    for(int ixu = x0; ixu <= x1; ixu++) {
      int ix = ((ixu % nx) + nx) % nx; //periodic x: wrap the index
      for(int iy = y0; iy <= y1; iy++)
        for(int iz = z0; iz <= z1; iz++) {
          size_t k = ix + (size_t)nx * (iy + (size_t)ny * iz);
          if(solid[k]) continue;
          double p[3] = {-dim + (ix + 0.5) * gx, -dim + (iy + 0.5) * gy, (iz + 0.5) * gz};
          if(rock_distance(R, p, nr) < 0.0) {
            solid[k] = 1;
            n_solid++;
          }
        }
    }
  }
};

double bed_porosity_built = 1.0; //porosity of the bed actually built, set by build_bed()
double bed_pore_volume = 0.0; //its pore volume in m^3, set by build_bed()

//RockMode::bed, filling the box from the floor to the ceiling at z = top: see
//the bed_* settings
void build_bed(double dim, double top) {
  std::mt19937 gen(rock_seed); //own generator: does not shift init_rng in sph.cpp
  std::uniform_real_distribution<double> u(0.0, 1.0);
  BedGrid grid(dim, top);
  std::vector<std::vector<std::array<double, 3>>> corners; //per grain, relative to its centre
  int tries = 0;
  while(grid.porosity() > bed_porosity && tries < bed_max_tries) {
    tries++;
    double Q[3][3];
    random_rotation(gen, Q);
    double size = bed_size[0] + u(gen) * (bed_size[1] - bed_size[0]);
    double c[3] = {0.0, 0.0, 0.0};
    Rock R = make_rock(c, size, Q);
    double rin = inner_radius(R);
    R.c[0] = -dim + u(gen) * 2.0 * dim;
    R.c[1] = -dim + u(gen) * 2.0 * dim;
    //z kept rin/2 off the floor and the ceiling: grains centred closer are
    //mostly cut away by the wall and pile up into a solid layer along it
    //(porosity ~0.15 there). The bed is only a few grains high, so the walls
    //still order the grains into rough layers.
    R.c[2] = 0.5 * rin + u(gen) * (top - rin);
    std::vector<std::array<double, 3>> cr = rock_corners(R, 0.0);
    //Check the grain; if all it does wrong is leave a narrow throat to one
    //other grain, slide it along the line between their centres until they
    //touch, and check again. Without this most grains are rejected and the
    //placement jams at a porosity of ~0.5.
    bool ok = false;
    for(int snap = 0; snap <= bed_snaps; snap++) {
      //walls: cut by the wall (a corner beyond it) or at least bed_min_gap away
      double wall_gap[4] = {1e300, 1e300, 1e300, 1e300}; //-y/+y, floor, ceiling, -x/+x
      for(const std::array<double, 3> &x : cr) {
        wall_gap[0] = std::min({wall_gap[0], R.c[1] + x[1] + dim, dim - R.c[1] - x[1]});
        wall_gap[1] = std::min(wall_gap[1], R.c[2] + x[2]);
        wall_gap[2] = std::min(wall_gap[2], top - R.c[2] - x[2]);
        wall_gap[3] = std::min({wall_gap[3], R.c[0] + x[0] + dim, dim - R.c[0] - x[0]});
      }
      bool bad = R.c[2] < 0.0 || R.c[2] > top || R.c[1] < -dim || R.c[1] > dim;
      for(int w = 0; w < (periodic_x ? 3 : 4) && !bad; w++)
        if(wall_gap[w] > 0.0 && wall_gap[w] < bed_min_gap) bad = true;
      int n_narrow = 0, narrow = -1;
      double narrow_gap = 0.0;
      for(size_t j = 0; j < rocks.size() && !bad; j++) {
        double dx = min_image_x(R.c[0] - rocks[j].c[0]), dy = R.c[1] - rocks[j].c[1], dz = R.c[2] - rocks[j].c[2];
        double dist = sqrt(dx * dx + dy * dy + dz * dz);
        if(dist >= R.radius + rocks[j].radius + bed_min_gap) continue; //far apart: fine
        if(dist < bed_core * (rin + inner_radius(rocks[j])))
          bad = true; //merged too far
        else {
          double gap = rock_gap(R, cr, rocks[j], corners[j]);
          if(gap > 0.0 && gap < bed_min_gap) { //a throat the fluid cannot pass
            n_narrow++;
            narrow = j;
            narrow_gap = gap;
          }
        }
      }
      if(bad) break;
      if(n_narrow == 0) {
        ok = true;
        break;
      }
      if(n_narrow > 1 || snap == bed_snaps) break;
      //slide towards grain `narrow` by the gap plus a little, so they overlap slightly
      double dx = min_image_x(rocks[narrow].c[0] - R.c[0]), dy = rocks[narrow].c[1] - R.c[1], dz = rocks[narrow].c[2] - R.c[2];
      double dist = sqrt(dx * dx + dy * dy + dz * dz), step = (narrow_gap + 0.01) / dist;
      R.c[0] = wrap_x(R.c[0] + step * dx);
      R.c[1] += step * dy;
      R.c[2] += step * dz;
    }
    if(!ok) continue;
    rocks.push_back(R);
    corners.push_back(cr);
    grid.add(R);
  }
  bed_porosity_built = grid.porosity();
  bed_pore_volume = bed_porosity_built * 4.0 * dim * dim * top;
  std::cout << "bed: " << rocks.size() << " grains after " << tries << " tries, porosity "
            << bed_porosity_built << " (target " << bed_porosity << ")" << std::endl;
  if(bed_porosity_built > bed_porosity + 0.01)
    std::cout << "  warning: the target porosity was not reached, so the pores have room for more fluid than there is. "
              << "Raise bed_max_tries, lower bed_min_gap or widen bed_size." << std::endl;
}

//Fills `rocks` and writes rocks.txt. dim = box half-width in x and y,
//zheight = the ceiling; range = how far from its faces a rock acts on the
//fluid (the repulsion range, or the smoothing length for the no-slip drag);
//steps_per_frame is only recorded in rocks.txt, for render_pyvista.py.
void setup_rocks(double dim, double zheight, int steps_per_frame, double range) {
  rocks.clear();
  if(rock_mode != RockMode::none) load_rock_shape();
  if(rock_mode == RockMode::file) {
    //CSV, one rock per row: x, y, z, size, yaw_deg, tilt_deg. Lines starting
    //with # and blank lines are skipped, and so is a header row (any row
    //whose first field is not a number).
    std::ifstream file(rock_file);
    if(!file.is_open()) {
      std::cerr << "setup_rocks: could not open " << rock_file << " (rock_mode = RockMode::file)" << std::endl;
      exit(1);
    }
    std::string line;
    int lineno = 0;
    while(std::getline(file, line)) {
      lineno++;
      size_t first = line.find_first_not_of(" \t\r");
      if(first == std::string::npos || line[first] == '#') continue;
      for(size_t k = 0; k < line.size(); k++)
        if(line[k] == ',') line[k] = ' ';
      std::stringstream ss(line);
      double row[6];
      int nread = 0;
      while(nread < 6 && ss >> row[nread]) nread++;
      if(nread == 0) continue; //header row
      std::string extra;
      if(nread < 6 || ss >> extra) {
        std::cerr << "setup_rocks: " << rock_file << " line " << lineno << ": expected 6 numbers "
                  << "(x, y, z, size, yaw_deg, tilt_deg), got: " << line << std::endl;
        exit(1);
      }
      if(row[3] <= 0.0) {
        std::cerr << "setup_rocks: " << rock_file << " line " << lineno << ": size must be > 0" << std::endl;
        exit(1);
      }
      double Q[3][3];
      yaw_tilt(row[4], row[5], Q);
      row[0] = wrap_x(row[0]); //min_image_x needs the centres inside one period
      rocks.push_back(make_rock(row, row[3], Q));
    }
  } else if(rock_mode == RockMode::random) {
    std::mt19937 gen(rock_seed); //own generator: does not shift init_rng in sph.cpp
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const int max_tries = 100000;
    int tries = 0;
    while((int)rocks.size() < n_rocks) {
      if(++tries > max_tries) {
        std::cerr << "setup_rocks: could only place " << rocks.size() << " of " << n_rocks
                  << " rocks without overlap. Lower n_rocks, rock_random_size or rock_min_gap." << std::endl;
        exit(1);
      }
      double Q[3][3];
      random_rotation(gen, Q);
      double size = rock_random_size[0] + u(gen) * (rock_random_size[1] - rock_random_size[0]);
      double c[3] = {0.0, 0.0, 0.0};
      Rock R = make_rock(c, size, Q);
      double margin = R.radius + rock_min_gap;
      //x is periodic when periodic_x, so only y and the floor need a wall margin
      double xlo = periodic_x ? -dim : -dim + margin, xhi = periodic_x ? dim : dim - margin;
      double ylo = -dim + margin, yhi = dim - margin;
      double zlo = std::max(rock_random_z[0], margin), zhi = rock_random_z[1];
      if(xlo >= xhi || ylo >= yhi || zlo >= zhi) continue; //this rock is too big for the box
      R.c[0] = xlo + u(gen) * (xhi - xlo);
      R.c[1] = ylo + u(gen) * (yhi - ylo);
      R.c[2] = zlo + u(gen) * (zhi - zlo);
      bool clear = true;
      for(size_t j = 0; j < rocks.size() && clear; j++) {
        double dx = min_image_x(R.c[0] - rocks[j].c[0]), dy = R.c[1] - rocks[j].c[1], dz = R.c[2] - rocks[j].c[2];
        if(sqrt(dx * dx + dy * dy + dz * dz) < R.radius + rocks[j].radius + rock_min_gap) clear = false;
      }
      if(clear) rocks.push_back(R);
    }
  } else if(rock_mode == RockMode::bed) {
    build_bed(dim, zheight);
  } //RockMode::none: nothing to build
  for(size_t i = 0; i < rocks.size(); i++) rocks[i].reach = corner_radius(rocks[i], range);

  //rocks.txt: what render_pyvista.py draws. Not *.dat, so the frame globs
  //(and `make fresh`) leave it alone.
  std::ofstream f("rocks.txt");
  f << "# rocks used by sph.cpp. For each rock: its centre, then one line per face," << std::endl
    << "# \"nx ny nz d\" = outward unit normal and distance from the centre at full size." << std::endl
    << "# The rocks grow from a point to full size over ramp_steps steps." << std::endl;
  f << std::setprecision(10);
  f << "ramp_steps " << rock_ramp_steps << std::endl;
  f << "steps_per_frame " << steps_per_frame << std::endl;
  f << "box_dim " << dim << std::endl; //box half-width and ceiling, for render_pyvista.py
  f << "box_zheight " << zheight << std::endl;
  for(size_t i = 0; i < rocks.size(); i++) {
    f << "rock " << rocks[i].c[0] << " " << rocks[i].c[1] << " " << rocks[i].c[2] << std::endl;
    for(size_t k = 0; k < rocks[i].d.size(); k++)
      f << rocks[i].n[k][0] << " " << rocks[i].n[k][1] << " " << rocks[i].n[k][2] << " " << rocks[i].d[k] << std::endl;
  }
  std::cout << "rocks: " << rocks.size() << " (" << rock_mode_name(rock_mode) << "), written to rocks.txt" << std::endl;
}

//The rocks a particle can touch, so it does not test all of them twice a step.
//One per particle: the parallel loops only ever touch their own particle's.
struct NearbyRocks {
  std::vector<int> ids; //in increasing order, within reach + rock_list_skin of ref
  double ref[3]; //where the particle was when ids was built
  bool valid = false;
};

//Rebuilds the list once the particle has moved more than skin/2 from where it
//was built. Until then every rock it could reach is still on the list. reach is
//the full-size bound, so the growth ramp needs no refresh of its own.
inline void refresh_nearby_rocks(NearbyRocks &nearby, const double r[3]) {
  if(nearby.valid) {
    double dx = min_image_x(r[0] - nearby.ref[0]), dy = r[1] - nearby.ref[1], dz = r[2] - nearby.ref[2];
    if(dx * dx + dy * dy + dz * dz <= 0.25 * rock_list_skin * rock_list_skin) return;
  }
  nearby.ids.clear();
  for(size_t ir = 0; ir < rocks.size(); ir++)
    if(rock_within(rocks[ir], r, rocks[ir].reach + rock_list_skin)) nearby.ids.push_back(ir);
  for(int j = 0; j < 3; j++) nearby.ref[j] = r[j];
  nearby.valid = true;
}

//Acceleration on a particle at r from the rocks: the same wall_repulsion() as
//the box walls (range r0, strength D), along the nearest face's outward
//normal. Returned in f (the caller multiplies by density, like the wall terms).
inline void rock_force(const double r[3], double r0, double D, double f[3], NearbyRocks &nearby) {
  f[0] = f[1] = f[2] = 0.0;
  refresh_nearby_rocks(nearby, r);
  for(size_t n = 0; n < nearby.ids.size(); n++) {
    int ir = nearby.ids[n];
    if(!rock_within(rocks[ir], r, rocks[ir].reach)) continue; //farther than range (>= r0) from every face: no force
    double nr[3];
    double frock = wall_repulsion(rock_distance(rocks[ir], r, nr), r0, D);
    f[0] += frock * nr[0];
    f[1] += frock * nr[1];
    f[2] += frock * nr[2];
  }
}

//Calls fn(d, n) for each rock that may be within `range` (setup_rocks) of r,
//with d the distance to its surface (negative inside) and n the outward unit
//normal of the nearest face. d can be larger than range: the caller decides.
template <class Fn>
inline void for_each_rock_face(const double r[3], NearbyRocks &nearby, Fn fn) {
  refresh_nearby_rocks(nearby, r);
  for(size_t k = 0; k < nearby.ids.size(); k++) {
    const Rock &R = rocks[nearby.ids[k]];
    if(!rock_within(R, r, R.reach)) continue;
    double nr[3];
    double d = rock_distance(R, r, nr);
    fn(d, (const double *)nr);
  }
}

//Whether r is inside a rock or closer than clear to one (for placing particles)
inline bool near_any_rock(const double r[3], double clear) {
  double nr[3];
  for(const Rock &R : rocks)
    if(rock_within(R, r, R.radius + clear) && rock_distance(R, r, nr) < clear) return true;
  return false;
}

//Same safety net as the walls: put a particle that got inside rock R back onto
//the nearest face and remove the velocity component pointing into the rock.
//Returns whether it moved the particle.
inline bool clamp_to_rock(const Rock &R, double r[3], double v[3]) {
  if(!rock_within(R, r, R.radius)) return false; //outside the bounding sphere: not inside the rock
  double nr[3];
  double d = rock_distance(R, r, nr);
  if(d >= 0.0) return false;
  for(int j = 0; j < 3; j++) r[j] -= d * nr[j];
  r[0] = wrap_x(r[0]);
  double vn = v[0] * nr[0] + v[1] * nr[1] + v[2] * nr[2];
  if(vn < 0.0)
    for(int j = 0; j < 3; j++) v[j] -= vn * nr[j];
  return true;
}

inline void rock_clamp(double r[3], double v[3], NearbyRocks &nearby) {
  refresh_nearby_rocks(nearby, r);
  for(size_t n = 0; n < nearby.ids.size(); n++) {
    if(!clamp_to_rock(rocks[nearby.ids[n]], r, v)) continue;
    //the push can be large enough to leave the list's range, and where grains
    //overlap (RockMode::bed) it can land inside a rock already checked: go
    //over all of them again, a few times for a crevice between merged grains
    for(int pass = 0; pass < 3; pass++) {
      bool moved = false;
      for(size_t ir = 0; ir < rocks.size(); ir++) moved |= clamp_to_rock(rocks[ir], r, v);
      if(!moved) break;
    }
    return;
  }
}

//growth ramp: rock size goes 0 -> 1 over the first rock_ramp_steps steps
inline void rock_grow(int ts) {
  rock_scale = (ts < rock_ramp_steps) ? (double)ts / std::max(rock_ramp_steps, 1) : 1.0; //max: no warning when the ramp is 0
}

#endif
