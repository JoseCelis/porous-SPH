#include "geometry.h"
#include "kernel.h"
#include "rocks.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

/*******time parameteres******/
//dt set by CFL: dt <= 0.4*h/cvel, h_water~0.0736, cvel=80 -> dt<=0.00037
const int n_steps = 100000; //number of time steps
const double dt = 0.00005; //0.0003
const int frame_every = 1000; //write a frame (NNN.dat) every this many steps
//reorder the particles in memory by grid cell every this many steps (see
//sort_by_cell); they move far less than a cell in that time
const int sort_every = 50;

/*****cvel warm-up ramp*******/
//a freshly-placed (random) particle field has large local density variance;
//starting stiff (target cvel) reacts to that variance with huge pressure spikes.
//Ramping cvel up from a soft start gives the field time to settle first.
const double cvel_ramp_start = 10.0;
const int cvel_ramp_steps = 3000;

/*****water fluid paramenters******/
const double rho_water = 998.29; // kg/m^3
//n_water = 0 runs without water: everything below handles a phase with no
//particles. 000.data can keep its water rows; they are skipped (see
//initial_cond). vol_water still counts in vol_total, so the box, the rock bed
//and 000.data stay the same whether water is on or off; set vol_water = 0 as
//well to size the box for petroleum alone (that needs a new 000.data).
const int n_water = 0; //number of particles (was 100)
const double vol_water = 0.01; //m^3
//Monaghan stiffness rule: cvel >= 10*Vmax; Vmax~6.8 m/s from the drop impact -> cvel>=68
const double cvel_water = 80.0; //speed of sound of the fluid
const double gamma_water = 7.0; //adiabatic constant
//Viscosity in Pa s, scaled up from water's real 0.001 (see mu_petroleum).
const double mu_water = 3.5; //viscosity
const double buoyancy_water = 0.0;
const double sigma_water = 0.0728; //surface tension constant
const double threshold_water = 6.768; //was 7.065 for poly6; see the note on kernel_vol_const
//buoyancy must stay 0: the explicit (rho-rho0)*(-g) term double-counts the
//buoyancy that the pressure gradient already produces from the rho0
//difference, and because it is divided by density it makes the *effective*
//gravity -9.82*(2 - rho0/rho). Any particle below half rest density then
//accelerates upward, which is a runaway (dilute -> push up -> more dilute).

/*****petroleum (crude oil) fluid parameters******/
//medium crude, ~31 API at 20°C. Replaces the old light-oil phase, which ran at an
//artificial 400 kg/m^3; at 870 the density contrast with water is only ~13%, so
//the phases separate much more slowly than before.
const double rho_petroleum = 870.0; // kg/m^3
//59500 particles of 4.5e-5 m^3 each (the same particle size as the earlier
//46750 in 2.10376 m^3) fill the pores of the rock bed, leaving ~1% free at
//the top; 60000 no longer fit (fill_lattice runs out of room). Settled, the
//petroleum packs at ~22800 particles per m^3 of pore, more than the 22200 per
//m^3 of rest spacing, because the weight above presses it into the wall
//force's standoff layer along the rock faces.
const int n_petroleum = 59500; //number of particles
const double vol_petroleum = 2.677512; // m^3
const double cvel_petroleum = 80.0; // speed of sound of the fluid, matched to cvel_water for consistency
const double gamma_petroleum = 7.0; // adiabatic constant
//Same scale as mu_water (3.5 <-> water's 1 mPa s), so 10x water like a medium
//crude (~10 mPa s). The scale-up is deliberate: the model's pores are ~0.1 m
//wide, a thousand times a real reservoir's, and real crude in gaps that wide
//would flow like a fast stream instead of seeping through rock. Flow in rock
//is viscous-dominated (pore Reynolds number << 1, Darcy's law); at 35 Pa s,
//nu = mu/rho ~ 0.04 m^2/s and the pore Reynolds number v*d/nu stays ~0.1.
const double mu_petroleum = 35.0; // viscosity
const double buoyancy_petroleum = 0.0; //see buoyancy_water
const double sigma_petroleum = 0.027; // surface tension constant, N/m (crude: ~0.025-0.030)
const double threshold_petroleum = 5.748; //was 6.0 for poly6; see the note on kernel_vol_const

/*****petroleum-water interface parameters******/
//repulsive force between unlike phases, keeps them from interpenetrating/mixing;
//real crude-water interfacial tension is ~0.02-0.03 N/m
const double sigma_interphase = 0.05; // try 0.02 N/m

/******Smoothing length / particle spacing ratio*******/
//h = (kernel_vol_const*315*Vol/(64*pi*N))^(1/3), i.e. h/s = (c*315/(64*pi))^(1/3)
//with s the rest particle spacing. 5.1063 gives h/s = 2.0, about 33 neighbours.
//h is the SUPPORT RADIUS, so in the cubic spline's usual 2H convention this is
//H/s = 1.0 -- comfortably below the H/s ~ 1.5 where the spline starts to suffer
//the pairing instability.
//At this ratio the cubic-spline density sum on a rest-spaced lattice returns
//0.99997*rho0, i.e. the reference state sits essentially exactly at rho0 and
//the EOS restores symmetrically in both directions. (poly6 returned 1.010 here
//and 0.963 at the original 3.05761318, where the 3.7% deficit drove the rest
//pressure negative and it was then clamped to zero, leaving the fluid with no
//restoring stiffness at its own equilibrium.)
//The surface-tension thresholds are tied to this choice: the colour-field
//normal at a flat free surface is 0.958x its poly6 value, so threshold_water and
//threshold_petroleum were rescaled by that factor to keep surface detection identical.
const double kernel_vol_const = 5.1063;

/******Random initial conditions******/
//One generator for every random draw in the set-up: the cube jitter, the
//layered positions.
//The seed is fixed, so a run is reproducible. The file start draws nothing.
//rocks.h has its own generator (rock_seed), so the two never shift each other.
const unsigned int init_seed = 0;
mt19937 init_rng(init_seed);
//uniform in [0, 1)
inline double uniform01() {
  return uniform_real_distribution<double>(0.0, 1.0)(init_rng);
}

/******Drop released above the equilibrium pool*******/
//Shape of the drop: sphere, cube, or none. Use none for the settling pass that
//generates 000.data: the file reader expects exactly n_water+n_petroleum rows, so the run
//that writes it must not carry any drop particles.
//Otherwise the particles sit on a
//simple-cubic lattice at the rest spacing of the drop's phase, s_drop, so the
//drop starts at that phase's rest density rather than artificially compressed
//or dilute, and the offsets are exactly symmetric under
//reflection through the drop centre in all three axes (no random jitter).
enum class DropShape {
  none,
  sphere,
  cube
};
const DropShape drop_shape = DropShape::none;
//Drop radius in lattice cells. The kernel support is 2 cells (h/s = 2), so a
//drop of radius 1 or 2 is essentially all surface: its density sum never
//reaches rho0, the EOS pressure clamps to 0, and it disperses in flight
//instead of holding together as a drop.
//Resulting n_drop -- sphere: 7, 33, 123, 257 for R = 1, 2, 3, 4
//                   cube (2R+1)^3: 27, 125, 343, 729
const int drop_radius_cells = 7;
const double drop_x = 0.0, drop_y = 0.0, drop_z = 3.0;
const unsigned int drop_phase = 2; //1 = water, 2 = petroleum
//rest spacing of the drop's phase. Each phase's particle mass comes from its own
//vol/n, so a lattice at the other phase's spacing would start the drop too
//dense or too dilute.
const double s_drop = cbrt(drop_phase == 1 ? vol_water / n_water : vol_petroleum / n_petroleum);

//One entry of a particle's half neighbour list. The separation is computed once
//in press_calc(); the positions do not move before forces() has used it.
struct Neighbour {
  int j;
  double dr[3]; //r_i - r_j, minimum image in x
  double r; //|dr|
};

struct Offset {
  double x, y, z;
};

//Lattice offsets for the drop, in units of s_drop. n_drop is
//taken from this same function, so the particle count can never disagree with
//the placement loop.
vector<Offset> drop_offsets() {
  vector<Offset> off;
  if(drop_shape == DropShape::none) return off; //no drop: n_drop == 0
  const int R = drop_radius_cells;
  const bool sphere = (drop_shape == DropShape::sphere);
  for(int ix = -R; ix <= R; ix++)
    for(int iy = -R; iy <= R; iy++)
      for(int iz = -R; iz <= R; iz++) {
        if(sphere && (ix * ix + iy * iy + iz * iz > R * R)) continue;
        Offset o;
        o.x = ix;
        o.y = iy;
        o.z = iz;
        off.push_back(o);
      }
  return off;
}

const int n_drop = (int)drop_offsets().size();

const int n_initial = n_water + n_petroleum + n_drop; //particles at the start
//particles in the simulation now: n_initial at the start, fewer once the well
//(see produce()) has taken some out. They are always body[0 .. N-1].
int N = n_initial;
const double vol_total = vol_water + vol_petroleum;

/******Production well******/
//A vertical well at the bottom of the reservoir. Its open (perforated) section
//is a cylinder of radius well_radius around the vertical line through
//(well_x, well_y), from the floor up to well_top. A particle that flows into it
//is produced: taken out of the simulation and counted (produce()). Nothing
//pumps: the petroleum drains into the well under gravity, pushed through the
//pores by the weight of the fluid above (gravity drainage). The open section
//sits in the pores at the bottom centre of the bed, which is ~70% fluid there.
//The radius is ~3 particle spacings, the least that resolves an opening.
const bool use_well = false; //off: the run models a resting piece of ground, not production
const double well_x = 0.0, well_y = 0.0; //m, the well's axis
const double well_radius = 0.10; //m
const double well_top = 0.30; //m above the floor
int n_produced[3] = {0, 0, 0}; //by phase (1 water, 2 petroleum)
double vol_produced[3] = {0.0, 0.0, 0.0}; //m^3 at rest density, by phase

/******Per-thread sums for the pair loops******/
//A pair (i, j) is stored once, on i, and its loop also has to add the reaction
//to j, which another thread may be updating at the same moment. Instead of
//making every such write atomic (a locked add, several per pair), each thread
//adds into its own block of thread_sums, and the blocks are added up after the
//loop (thread_sum). A block holds up to 3 values per particle.
//The pair loops use schedule(static), so for a given number of threads the
//result is the same on every run. With one thread the sums run in exactly the
//order of a serial loop.
const size_t thread_sums_stride = (size_t)3 * n_initial; //room for every particle there ever is
vector<double> thread_sums(omp_get_max_threads() * thread_sums_stride);
int n_sum_threads = 1; //threads of the last pair loop

//this thread's block; call it inside the parallel region, before the loop
inline double *my_thread_sums() {
  if(omp_get_thread_num() == 0) n_sum_threads = omp_get_num_threads();
  return thread_sums.data() + omp_get_thread_num() * thread_sums_stride;
}

//entry k, added over the threads of the last pair loop
inline double thread_sum(size_t k) {
  double s = thread_sums[k];
  for(int t = 1; t < n_sum_threads; t++) s += thread_sums[t * thread_sums_stride + k];
  return s;
}
//smoothing length of n particles filling volume vol (see the note on kernel_vol_const)
//0 for a phase with no particles
inline double smoothing_length(double vol, int n) {
  if(n <= 0) return 0.0;
  return cbrt(315 * vol * kernel_vol_const / (64 * M_PI * n));
}
const double h_water_ref = smoothing_length(vol_water, n_water); //per-phase smoothing lengths, for use outside the Particle class
const double h_petroleum_ref = smoothing_length(vol_petroleum, n_petroleum);
//the larger smoothing length of the phases present: the lengthscale of the
//boundary forces (water's, as long as there is water)
const double h_max_ref = max(h_water_ref, h_petroleum_ref);
//Box half-width. The box is (2*box_dim) x (2*box_dim) x (ceiling at 2*box_dim).
//Without a rock bed the fluid fills its lower half. With RockMode::bed the bed
//fills the whole box and the box is sized for bed_pore_volume of pore space,
//independent of the fluid, so changing the amount of petroleum keeps the same
//box and rocks. The value is the box of the first full bed, sized then as
//(0.01 + 2.10376) m^3 of fluid plus 28% room, written so that box_dim (and so
//every rock) comes out bit for bit as it did. Fill the pores with
//~21800 particles per m^3 (see n_petroleum); keep a few percent free at the
//top, so the ceiling never has to hold the fluid's whole pressure, which its
//repulsion is not built for.
const double bed_pore_volume_target = (0.01 + 2.10376) * (1.0 + 0.28); //m^3, ~2.70
const double box_dim = (rock_mode == RockMode::bed) ? cbrt(bed_pore_volume_target / (8.0 * bed_porosity))
                                                    : cbrt(vol_total / 4.0);

/******Boundary repulsion parameters******/
//Smooth push-back as a particle nears a wall. Range is HALF a smoothing length,
//i.e. about one particle spacing: at a full h (two spacings) the wall holds the
//near-wall layers ~1.5 spacings clear of the floor, which opens a gap and lifts
//the whole column. D must still be large enough to carry the hydrostatic load
//of the column: rho*g*depth spread over one particle's footprint s^2, i.e.
//g*depth/s, needs ~140 m/s^2 for a 0.63 m pool and ~540 m/s^2 for the ~2 m
//rock bed. D = 1000 keeps the bed's bottom layer about 0.3*r0 off the floor.
//Fast particles that beat it are caught by the (dissipative) clamp in
//use_boundaries().
const double boundary_r0 = 0.5 * h_max_ref;
const double boundary_D = 1000.0; //wall_repulsion() itself is in geometry.h, with periodic_x

/******No-slip drag at the rock faces******/
//Without it the rocks only push along their normals, so the fluid slides
//freely along every face and the bed barely resists flow. Real rock holds the
//fluid next to it still (no-slip), and that drag along the pore walls is what
//makes flow through rock slow (Darcy's law, permeability).
//The rock is treated as fluid at rest: particle i feels the same Morris
//viscous pull as from its fluid neighbours (see the pair loop), from ghost
//particles filling the rock at the rest number density. Their velocity is
//extrapolated through the face as in Morris et al. (1997), v_ghost =
//-(d_ghost/d_i) v_i, so the velocity reaches zero AT the face; the factor
//beta = 1 + d_ghost/d_i on the relative velocity is capped at
//no_slip_beta_max so a particle very close to the face does not stop
//instantly. The sum over the ghosts is done once, as an integral over the
//half-space behind the face (NoSlipTable). Only the velocity along the face is
//dragged: the normal part is the repulsion's job.
const bool rock_no_slip = true;
const double no_slip_beta_max = 1.5; //Morris et al. (1997)

//c(d) for one phase: the drag on a particle at distance d from a face is
//a = -c(d) v_tangential / density^2 (after the loop's division by density).
//  c(d) = 2 mu rho0 K(d)  (each ghost has the particle's mass m, and there are
//                          rho0/m of them per unit volume),
//  K(d) = sum over the ghosts of beta |dW/dr| / r
//       = 2 pi integral_d^h beta(z) W(z) dz,
//using that the ghosts at normal distance z from the particle form a disc
//whose |dW/dr|/r integrates to 2 pi W(z). (The av_eps softening of the pair
//term is left out.)
struct NoSlipTable {
  double h = 0.0;
  vector<double> c; //at d = h*k/(size-1)
  void build(double h_, double mu, double rho0) {
    h = h_;
    const int n_d = 256, n_z = 512; //table points, Simpson intervals
    c.assign(n_d, 0.0);
    for(int k = 0; k < n_d - 1; k++) { //c = 0 at d = h
      double d = h * k / (n_d - 1);
      double dz = (h - d) / n_z, K = 0.0;
      for(int m = 0; m <= n_z; m++) {
        double z = d + m * dz;
        double beta = (d > 0.0) ? min(no_slip_beta_max, 1.0 + (z - d) / d) : no_slip_beta_max;
        double w = (m == 0 || m == n_z) ? 1.0 : (m % 2 ? 4.0 : 2.0);
        K += w * beta * kernel_cubic(h, z);
      }
      K *= 2.0 * M_PI * dz / 3.0;
      c[k] = 2.0 * mu * rho0 * K;
    }
  }
  double operator()(double d) const {
    if(d >= h) return 0.0;
    if(d < 0.0) d = 0.0; //inside the rock until the clamp: as at the face
    double x = d / h * (c.size() - 1);
    size_t k = (size_t)x;
    if(k >= c.size() - 1) return c.back();
    return c[k] + (x - k) * (c[k + 1] - c[k]);
  }
};
NoSlipTable no_slip[3]; //by phase (1 water, 2 petroleum), built in initialize()

//caps a single surface-tension contribution's acceleration magnitude: the CSF
//normal estimate is noisy at a sparsely-sampled free surface, and the kernel
//Laplacian is largest at small separations, so an occasional pair can otherwise
//"pop" a particle with an outsized, spurious kick
const double surface_tension_amax = 50.0; //m/s^2

/******Relaxation damping******/
//Artificial velocity damping, a = -friction*v, in 1/s. This is a RELAXATION
//knob for settling the field to equilibrium, not a physical fluid property --
//turn it down or to 0 once you want real dynamics, since at 20/s it suppresses
//genuine fluid motion along with the numerical noise.
//The kernel inconsistency that used to leak energy in is gone: density and the
//pressure gradient now both come from kernel_cubic, so the pressure force is
//the exact gradient of the discrete thermal energy and the scheme conserves
//energy up to integrator error. h is uniform across both phases, so no grad-h
//(Omega) correction terms are needed for that to hold.
//One non-conservative term remains -- clamping negative pressure to 0 rectifies
//the EOS, pushing particles apart under compression without pulling them back
//under expansion. Prefer Monaghan artificial stress if that shows up.
//With the leak fixed, friction should no longer be needed to hold the field
//steady; drop it toward 0 and let av_alpha do the work.
const double friction = 0.0;

/******Monaghan artificial viscosity******/
//Pi_ij, the standard WCSPH dissipation term. It enters the momentum equation in
//exactly the same place as the pressure term, so it is simply added into
//(prhoi+prhoj) below; Pi_ij is symmetric in i,j, so the pair force stays
//antisymmetric and momentum is conserved exactly.
//
//The difference from the global `friction` above is what makes it useful here:
//Pi_ij is nonzero ONLY for pairs that are APPROACHING each other. It therefore
//dissipates relative motion -- acoustic ringing, particle disorder, the noise
//of a freshly placed field -- while a
//uniformly translating blob (a falling drop, a sloshing pool) has no
//approaching pairs and is left essentially untouched. `friction` cannot make
//that distinction: it damps the drop and the noise at the same rate.
//
//  alpha : linear term, the one that does the damping. Free-surface WCSPH
//          typically runs alpha ~ 0.01-0.1. alpha = 1.0 is the classic shock
//          value and would be heavily over-damped here. Set 0 to disable.
//  beta  : quadratic term, suppresses particle interpenetration at high Mach.
//          The flow here is Mach ~ 6.5/80 = 0.08, so 0 is fine; use beta = 2*alpha
//          if fast particles start passing through each other.
//  eps   : softens the denominator so mu stays finite as r -> 0.
const double av_alpha = 0.05;
const double av_beta = 0.0;
const double av_eps = 0.01;

class Boundaries;

class Particle {
private:
  double h, mass, rho0, density, mu, sigma, threshold, buoyancy, cvel, gamma; //fluid properties
  unsigned int phase;
  double normal[3], pressure; //calculated properties
  vector<Neighbour> neighbour_list;

public:
  double r[3];
  double v[3];
  double a[3];
  int id; //index at the start of the run; frames are written in this order
  NearbyRocks nearby_rocks;
  void set_phase(unsigned int ph);
  void set_density(double rho) { density = rho; };
  void ramp_cvel(double frac);
  void reinit();
  double kin_energy();
  friend void press_calc(Particle *body);
  friend void color_calc(Particle *body);
  friend void forces(Particle *body, Boundaries &limit);
  friend void write_frame(Particle *body, int count);
  friend void sort_by_cell(vector<Particle> &particles);
  friend void print_phases(Particle *body);
  friend void fill_lattice(Particle *body, int first, int count, unsigned int ph, double clear);
  friend void produce(vector<Particle> &particles);
};

void Particle::set_phase(unsigned int ph) {
  if(ph == 1) {
    phase = 1;
    h = smoothing_length(vol_water, n_water);
    rho0 = rho_water;
    mass = rho0 * vol_water / max(n_water, 1); //max: never called with n_water = 0, but avoids the division warning
    mu = mu_water;
    sigma = sigma_water;
    threshold = threshold_water;
    buoyancy = buoyancy_water;
    cvel = cvel_water;
    gamma = gamma_water;
  } else {
    phase = 2;
    h = smoothing_length(vol_petroleum, n_petroleum);
    rho0 = rho_petroleum;
    mass = rho0 * vol_petroleum / max(n_petroleum, 1);
    mu = mu_petroleum;
    sigma = sigma_petroleum;
    threshold = threshold_petroleum;
    buoyancy = buoyancy_petroleum;
    cvel = cvel_petroleum;
    gamma = gamma_petroleum;
  }
}

void Particle::ramp_cvel(double frac) {
  double target = (phase == 1) ? cvel_water : cvel_petroleum;
  cvel = cvel_ramp_start + (target - cvel_ramp_start) * frac;
}

void Particle::reinit() {
  pressure = 0.0;
  fill(normal, normal + 3, 0.0);
  fill(a, a + 3, 0.0);
  neighbour_list.resize(0);
}

double Particle::kin_energy() {
  //mass-weighted, so the sum is a real energy in J and phases with different
  //particle masses are compared on the same footing
  return 0.5 * mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

//The box: walls at x,y = +-dim (none in x when periodic_x), floor at z = 0,
//ceiling at zheight.
class Boundaries {
private:
  double boundary_x[2], boundary_y[2], boundary_z[2];

public:
  void set_boundaries(double dim, double zheight);
  friend void use_boundaries(Particle &body, Boundaries &limit);
  friend void forces(Particle *body, Boundaries &limit);
  friend int main();
};

void Boundaries::set_boundaries(double dim, double zheight) {
  boundary_x[0] = -dim;
  boundary_x[1] = dim;
  boundary_y[0] = -dim;
  boundary_y[1] = dim;
  boundary_z[0] = 0.0;
  boundary_z[1] = zheight;
  box_x0 = boundary_x[0];
  box_Lx = boundary_x[1] - boundary_x[0];
}

//How the particles start (the argument of initialize() in main()):
//  file    -> read the settled state in 000.data (n_water water rows, and up to
//             n_petroleum petroleum rows, topped up in the free pores), plus the drop
//  cube    -> water then petroleum on jittered lattices filling the box (and the
//             pores of the rock bed) from the floor up
//  layered -> petroleum at the bottom, water on top, at random positions
enum class InitialState {
  file,
  cube,
  layered
};

//Puts particles first .. first+count-1 in phase ph on a simple-cubic lattice at
//that phase's rest spacing s, layer by layer from the floor up, so they fill
//the pore space. It skips the sites in a rock or within clear*s of one
//(clear = 0.5: the standoff the wall force keeps), and the sites closer than
//(clear + 0.5) spacings to a particle already placed (0 .. first-1; for two
//phases, the mean of their spacings in place of s), so a second phase fills
//in around the first instead of starting above it. A smaller clear packs
//leftover gaps tighter, for topping up a settled state.
//A lattice, not uniform random: random placement puts many pairs at
//near-zero separation, where the pressure gradient is largest, and the run
//starts by exploding. The lattice starts every particle at rest density; the
//small jitter breaks the lattice symmetry so it does not behave like a crystal.
//The top layer is partial, which is the free surface.
void fill_lattice(Particle *body, int first, int count, unsigned int ph, double clear) {
  if(count == 0) return; //phase not present
  //dim must match the box set by set_boundaries so particles are placed
  //inside the actual domain instead of outside its walls
  const double dim = box_dim;
  const double s = cbrt(ph == 1 ? vol_water / max(n_water, 1) : vol_petroleum / max(n_petroleum, 1)); //the phase's rest spacing (max: no division warning)
  const double jit = 0.05 * s;
  const int nx = (int)(2.0 * dim / s);
  int i = first;
  for(double z = 0.5 * s; i < first + count; z += s) {
    if(z > 2.0 * dim) {
      cerr << "fill_lattice: the box is full after " << i << " of " << n_initial << " particles" << endl;
      exit(1);
    }
    for(int iy = 0; iy < nx && i < first + count; iy++)
      for(int ix = 0; ix < nx && i < first + count; ix++) {
        double p[3] = {-dim + (ix + 0.5) * s, -dim + (iy + 0.5) * s, z};
        if(near_any_rock(p, clear * s)) continue;
        bool taken = false;
        for(int k = 0; k < first && !taken; k++) {
          double dx = min_image_x(p[0] - body[k].r[0]), dy = p[1] - body[k].r[1], dz = p[2] - body[k].r[2];
          double gap = (clear + 0.5) * 0.5 * (s + cbrt(body[k].mass / body[k].rho0)); //the mean spacing, times clear + 0.5
          taken = dx * dx + dy * dy + dz * dz < gap * gap;
        }
        if(taken) continue;
        body[i].set_density(0.0);
        body[i].set_phase(ph);
        body[i].reinit();
        for(int j = 0; j < 3; j++) body[i].r[j] = p[j] + jit * (2 * uniform01() - 1.0);
        fill(body[i].v, body[i].v + 3, 0.0);
        i++;
      }
  }
}

void initial_cond(InitialState state, Particle *body) {

  if(state == InitialState::cube) {
    if(n_drop > 0) {
      cerr << "initial_cond: the cube start places no drop; set drop_shape = DropShape::none" << endl;
      exit(1);
    }
    //water at the bottom (it is the denser phase), petroleum above it
    fill_lattice(body, 0, n_water, 1, 0.5);
    fill_lattice(body, n_water, n_petroleum, 2, 0.5);
  }

  if(state == InitialState::layered) {
    //petroleum starts at the bottom, water on top: the opposite of the buoyant
    //equilibrium, so the swap is visible as the simulation runs.
    //dim must match the box set by set_boundaries so the placement volume
    //(and therefore the SPH density estimate) is consistent with vol_water/vol_petroleum
    const double dim = box_dim;
    double zmid = dim / 2.0;
    for(int i = 0; i < N; i++) {
      body[i].set_density(0.0);
      body[i].reinit();
      fill(body[i].v, body[i].v + 3, 0.0);
      body[i].r[0] = (2 * uniform01() - 1.0) * dim; //(-dim,dim)
      body[i].r[1] = (2 * uniform01() - 1.0) * dim; //(-dim,dim)
      if(i < n_water) {
        body[i].set_phase(1); //water: upper band
        body[i].r[2] = zmid + uniform01() * (dim - zmid);
      } else {
        body[i].set_phase(2); //petroleum: lower band
        body[i].r[2] = uniform01() * zmid;
      }
    }
  }

  if(state == InitialState::file) {
    //Parse line by line with the commas turned into whitespace. Reading the
    //separator with `file>>comma` into a string only works when the commas are
    //themselves surrounded by spaces: against "x,y,z" the string extraction
    //runs to the next whitespace and swallows the entire rest of the line, so
    //each particle ends up holding one field from seven consecutive lines and
    //phase_int parses "-0" as 0 -> set_phase(0) -> every particle becomes petroleum.
    //Going through a stringstream makes the reader independent of the spacing.
    ifstream file;
    file.open("000.data");
    if(!file.is_open()) {
      cerr << "initial_cond: could not open 000.data" << endl;
      exit(1);
    }
    //Rows are matched by phase: the first n_water water rows become particles
    //0 .. n_water-1, the first n_petroleum petroleum rows the ones after. Rows
    //beyond those counts are skipped, so a file with water still works with
    //n_water = 0 (its water simply is not there).
    const int n_want[3] = {0, n_water, n_petroleum};
    int n_got[3] = {0, 0, 0}, n_skipped = 0, lineno = 0;
    string line;
    while(getline(file, line)) {
      lineno++;
      for(size_t c = 0; c < line.size(); c++)
        if(line[c] == ',') line[c] = ' ';
      istringstream ss(line);
      double x, y, z, vx, vy, vz;
      int phase_int;
      if(!(ss >> x >> y >> z >> vx >> vy >> vz >> phase_int)) continue; //skip blank/short lines
      if(phase_int != 1 && phase_int != 2) {
        cerr << "initial_cond: 000.data line " << lineno << ": phase is " << phase_int
             << ", expected 1 or 2" << endl;
        exit(1);
      }
      if(n_got[phase_int] == n_want[phase_int]) { //this phase is full
        n_skipped++;
        continue;
      }
      int i = (phase_int == 1) ? n_got[1] : n_water + n_got[2];
      body[i].set_density(0.0);
      body[i].reinit();
      body[i].r[0] = x;
      body[i].r[1] = y;
      body[i].r[2] = z;
      body[i].v[0] = vx;
      body[i].v[1] = vy;
      body[i].v[2] = vz;
      body[i].set_phase((unsigned int)phase_int);
      n_got[phase_int]++;
    }
    file.close();
    if(n_skipped > 0)
      cout << "000.data: skipped " << n_skipped << " rows beyond n_water/n_petroleum" << endl;
    if(n_got[1] != n_water) {
      cerr << "initial_cond: 000.data supplied " << n_got[1] << " water particles, expected " << n_water
           << " (columns must be x,y,z,vx,vy,vz,phase)" << endl;
      exit(1);
    }
    //Too few petroleum rows: top up with fill_lattice(), which puts the rest
    //in the free pore space, clear of the rocks and of the particles already
    //read (e.g. after raising n_petroleum to fill more of the pores). They
    //start on a lattice, so run a settling pass and save a new 000.data.
    if(n_got[2] < n_petroleum) {
      cout << "000.data: " << n_got[2] << " petroleum rows for n_petroleum = " << n_petroleum
           << "; placing the other " << n_petroleum - n_got[2] << " in the free pore space" << endl;
      //tighter than a fresh fill: the free space left in a settled state is
      //made of leftover gaps that a full-standoff lattice fits poorly
      fill_lattice(body, n_water + n_got[2], n_petroleum - n_got[2], 2, 0.35);
    }

    //The drop: a symmetric cluster released above the pool, built from the
    //same offsets that determined n_drop and scaled by its phase's rest
    //spacing (s_drop) so the drop begins at that phase's rest density. Deliberately not
    //jittered -- the symmetry is the point, so the splash stays axisymmetric.
    vector<Offset> off = drop_offsets();
    for(size_t k = 0; k < off.size(); k++) {
      int i = n_water + n_petroleum + (int)k;
      body[i].set_density(0.0);
      body[i].reinit();
      fill(body[i].v, body[i].v + 3, 0.0);
      body[i].set_phase(drop_phase);
      body[i].r[0] = drop_x + off[k].x * s_drop;
      body[i].r[1] = drop_y + off[k].y * s_drop;
      body[i].r[2] = drop_z + off[k].z * s_drop;
    }
  }
}

void press_calc(Particle *body) {
  //to make the code faster I calculate the density and the pressure in the same loop
#pragma omp parallel for
  for(int i = 0; i < N; i++) {
    body[i].reinit();
  }

  //uniform grid neighbour search: cell size = largest smoothing length, so any
  //pair within a particle's own h is guaranteed to lie within the surrounding
  //3x3x3 block of cells. Turns the neighbour search from O(N^2) into O(N).
  double xmin = body[0].r[0], xmax = body[0].r[0];
  double ymin = body[0].r[1], ymax = body[0].r[1];
  double zmin = body[0].r[2], zmax = body[0].r[2];
  double hmax = body[0].h;
  for(int k = 1; k < N; k++) {
    if(body[k].r[0] < xmin) xmin = body[k].r[0];
    if(body[k].r[0] > xmax) xmax = body[k].r[0];
    if(body[k].r[1] < ymin) ymin = body[k].r[1];
    if(body[k].r[1] > ymax) ymax = body[k].r[1];
    if(body[k].r[2] < zmin) zmin = body[k].r[2];
    if(body[k].r[2] > zmax) zmax = body[k].r[2];
    if(body[k].h > hmax) hmax = body[k].h;
  }
  //A non-finite position makes the (int) casts below produce arbitrary indices
  //and cells[...] then reads out of bounds, which shows up as a bare segfault
  //with no clue where it came from. Fail loudly instead.
  if(!(xmin <= xmax) || !(ymin <= ymax) || !(zmin <= zmax) || !(hmax > 0.0)) {
    cerr << "press_calc: particle positions are not finite (the run has diverged)."
         << " x[" << xmin << "," << xmax << "] y[" << ymin << "," << ymax << "] z[" << zmin << "," << zmax
         << "] hmax=" << hmax << endl;
    exit(1);
  }
  double cellsize = hmax;
  int nx = (int)((xmax - xmin) / cellsize) + 2;
  double cellsize_x = cellsize;
  if(periodic_x) {
    //the grid spans exactly one period, so cell 0 and cell nx-1 are neighbours.
    //cellsize_x = Lx/nx >= hmax keeps the 3-cell stencil wide enough.
    xmin = box_x0;
    nx = (int)(box_Lx / hmax);
    if(nx < 3) {
      cerr << "press_calc: periodic x needs box_Lx >= 3*h (Lx=" << box_Lx << ", h=" << hmax << ")" << endl;
      exit(1);
    }
    cellsize_x = box_Lx / nx;
  }
  int ny = (int)((ymax - ymin) / cellsize) + 2;
  int nz = (int)((zmax - zmin) / cellsize) + 2;
  vector<vector<int>> cells(nx * ny * nz);
  for(int k = 0; k < N; k++) {
    int cx = (int)((body[k].r[0] - xmin) / cellsize_x);
    int cy = (int)((body[k].r[1] - ymin) / cellsize);
    int cz = (int)((body[k].r[2] - zmin) / cellsize);
    cx = clamp(cx, 0, nx - 1); //rounding at the extremes must not index out of bounds
    cy = clamp(cy, 0, ny - 1);
    cz = clamp(cz, 0, nz - 1);
    cells[cx + nx * (cy + ny * cz)].push_back(k);
  }

#pragma omp parallel
  {
    //density sums, one block per thread (see thread_sums). The self term
    //m*W(0) goes into thread 0's block; the others start from zero.
    double *sum = my_thread_sums();
    const bool first_thread = (omp_get_thread_num() == 0);
    for(int i = 0; i < N; i++) sum[i] = first_thread ? body[i].mass * kernel_cubic(body[i].h, 0.0) : 0.0;
#pragma omp for schedule(static)
    for(int i = 0; i < N; i++) {
      double dr0, dr1, dr2, normdr;
      double rhoi = 0.0; //accumulate locally, flush once: see the note in forces()
      int cx = (int)((body[i].r[0] - xmin) / cellsize_x);
      int cy = (int)((body[i].r[1] - ymin) / cellsize);
      int cz = (int)((body[i].r[2] - zmin) / cellsize);
      cx = clamp(cx, 0, nx - 1); //must match the binning clamp above
      cy = clamp(cy, 0, ny - 1);
      cz = clamp(cz, 0, nz - 1);
      //Half stencil: the particle's own cell plus the 13 "forward" cells (the
      //offsets with dz > 0, or dz == 0 and dy > 0, or dz == dy == 0 and dx > 0)
      //instead of all 27. Every pair of adjacent cells is then visited from one
      //side only, so each pair of particles is still found exactly once, with
      //half the candidates. Periodic x keeps this true because nx >= 3: the cell
      //at +1 is never also the cell at -1.
      for(int dz = 0; dz <= 1; dz++) {
        int nzc = cz + dz;
        if(nzc >= nz) continue;
        for(int dy = (dz == 0) ? 0 : -1; dy <= 1; dy++) {
          int nyc = cy + dy;
          if(nyc < 0 || nyc >= ny) continue;
          for(int dx = (dz == 0 && dy == 0) ? 0 : -1; dx <= 1; dx++) {
            int nxc = cx + dx;
            if(periodic_x)
              nxc = (nxc + nx) % nx; //wrap across the periodic seam
            else if(nxc < 0 || nxc >= nx)
              continue;
            const bool own_cell = (dx == 0 && dy == 0 && dz == 0);
            vector<int> &cell = cells[nxc + nx * (nyc + ny * nzc)];
            for(size_t idx = 0; idx < cell.size(); idx++) {
              int j = cell[idx];
              if(own_cell && j <= i) continue; //inside one cell the index decides who stores the pair
              dr0 = min_image_x(body[i].r[0] - body[j].r[0]);
              dr1 = body[i].r[1] - body[j].r[1];
              dr2 = body[i].r[2] - body[j].r[2];
              double r2 = dr0 * dr0 + dr1 * dr1 + dr2 * dr2;
              //the cutoff is the h of the lower-indexed particle, as it was when the
              //pair was always stored on that particle: the set of pairs is unchanged
              double hcut = body[min(i, j)].h;
              if(r2 <= hcut * hcut) { //most candidates fail: no sqrt for those
                normdr = sqrt(r2);
                body[i].neighbour_list.push_back({j, {dr0, dr1, dr2}, normdr});
                if(body[i].phase == body[j].phase) {
                  rhoi += body[j].mass * kernel_cubic(body[i].h, normdr);
                  sum[j] += body[i].mass * kernel_cubic(body[j].h, normdr);
                }
              }
            }
          }
        }
      }
      sum[i] += rhoi;
    }
  }
#pragma omp parallel for
  for(int i = 0; i < N; i++) body[i].density = thread_sum(i);
  //Shepard renormalization: the same-phase-only density sum above
  //under-counts near the interface, since part of a particle's support
  //radius is legitimately occupied by the other phase but contributes
  //nothing to its same-phase density. shepard[i] approximates the fraction of
  //the kernel's normalized volume integral actually sampled by same-phase
  //neighbours (1.0 for a fully-sampled bulk particle, <1.0 near an
  //interface); dividing the raw density by it corrects the under-count
  //instead of just clamping the resulting negative pressure afterward.
  //shepard[i] is summed like the density: one block per thread, the self term
  //in thread 0's block
#pragma omp parallel
  {
    double *shepard = my_thread_sums();
    const bool first_thread = (omp_get_thread_num() == 0);
    for(int i = 0; i < N; i++) shepard[i] = first_thread ? body[i].mass / body[i].density * kernel_cubic(body[i].h, 0.0) : 0.0;
#pragma omp for schedule(static)
    for(int i = 0; i < N; i++) {
      double gi = 0.0; //accumulate locally, flush once: see the note in forces()
      for(size_t k = 0; k < body[i].neighbour_list.size(); k++) {
        int neigh = body[i].neighbour_list[k].j;
        if(body[i].phase == body[neigh].phase) {
          double normdr = body[i].neighbour_list[k].r;
          gi += body[neigh].mass / body[neigh].density * kernel_cubic(body[i].h, normdr);
          shepard[neigh] += body[i].mass / body[i].density * kernel_cubic(body[neigh].h, normdr);
        }
      }
      shepard[i] += gi;
    }
  }
  //only after the loop: the sums above need every particle's raw density
#pragma omp parallel for
  for(int i = 0; i < N; i++) {
    body[i].density = body[i].density / thread_sum(i);
  }

#pragma omp parallel for
  for(int i = 0; i < N; i++) {
    body[i].pressure = body[i].rho0 * body[i].cvel * body[i].cvel * (pow((body[i].density / body[i].rho0), body[i].gamma) - 1.0) / body[i].gamma; //Monagan equation 10.1
    if(body[i].pressure < 0.0) body[i].pressure = 0.0; //forbid tensile pressure: avoids the SPH tensile instability at under-sampled (interface) particles
  }
}

void color_calc(Particle *body) {
  //color calculations
#pragma omp parallel
  {
    double *sum = my_thread_sums(); //normal of particle k in sum[3*k .. 3*k+2]
    fill(sum, sum + 3 * N, 0.0);
#pragma omp for schedule(static)
    for(int i = 0; i < N; i++) {
      double dr0, dr1, dr2, normdr;
      //accumulate locally, flush once: see the note in forces()
      double ni0 = 0.0, ni1 = 0.0, ni2 = 0.0;
      for(size_t j = 0; j < body[i].neighbour_list.size(); j++) {
        const Neighbour &nb = body[i].neighbour_list[j];
        int neigh = nb.j;

        if(body[i].phase == body[neigh].phase) {
          normdr = nb.r;
          if(normdr < 1e-10) normdr = 1e-10; //avoid 0/0 for coincident particles

          dr0 = nb.dr[0] / normdr;
          dr1 = nb.dr[1] / normdr;
          dr2 = nb.dr[2] / normdr;

          double dwi = dkernel_cubic(body[i].h, normdr);
          double dwj = dkernel_cubic(body[neigh].h, normdr);
          ni0 += body[neigh].mass * dwi * dr0 / body[neigh].density;
          ni1 += body[neigh].mass * dwi * dr1 / body[neigh].density;
          ni2 += body[neigh].mass * dwi * dr2 / body[neigh].density;

          //newtons third law
          sum[3 * neigh + 0] -= body[i].mass * dwj * dr0 / body[i].density;
          sum[3 * neigh + 1] -= body[i].mass * dwj * dr1 / body[i].density;
          sum[3 * neigh + 2] -= body[i].mass * dwj * dr2 / body[i].density;
        }
      }
      sum[3 * i + 0] += ni0;
      sum[3 * i + 1] += ni1;
      sum[3 * i + 2] += ni2;
    }
  }
#pragma omp parallel for
  for(int i = 0; i < N; i++) {
    for(int j = 0; j < 3; j++) body[i].normal[j] = thread_sum(3 * i + j);
  }
}

void forces(Particle *body, Boundaries &limit) {
  press_calc(body);
  color_calc(body);
#pragma omp parallel
  {
    double *sum = my_thread_sums(); //acceleration*density of particle k in sum[3*k .. 3*k+2]
    fill(sum, sum + 3 * N, 0.0);
#pragma omp for schedule(static)
    for(int i = 0; i < N; i++) {
      double dr0, dr1, dr2, normdr, prhoj;
      double dv0, dv1, dv2;
      double normnormalj;
      //accumulate particle i's own share locally and add it to this thread's sums
      //once at the end of the loop body; the reaction on a neighbour goes into
      //the same sums (see thread_sums). Writing body[i].a or body[neigh].a here
      //would be a data race: another thread reaches the same particle through
      //its own neighbour_list, and lost updates break Newton's third law at
      //random and inject momentum and energy.
      double ai0 = 0.0, ai1 = 0.0, ai2 = 0.0;
      double prhoi = body[i].pressure / (body[i].density * body[i].density);
      double normnormali = sqrt(body[i].normal[0] * body[i].normal[0] + body[i].normal[1] * body[i].normal[1] + body[i].normal[2] * body[i].normal[2]);
      for(size_t j = 0; j < body[i].neighbour_list.size(); j++) {
        const Neighbour &nb = body[i].neighbour_list[j];
        int neigh = nb.j;

        prhoj = body[neigh].pressure / (body[neigh].density * body[neigh].density);

        normdr = nb.r;
        if(normdr < 1e-10) normdr = 1e-10; //avoid 0/0 for coincident particles

        dr0 = nb.dr[0] / normdr;
        dr1 = nb.dr[1] / normdr;
        dr2 = nb.dr[2] / normdr;

        dv0 = body[neigh].v[0] - body[i].v[0];
        dv1 = body[neigh].v[1] - body[i].v[1];
        dv2 = body[neigh].v[2] - body[i].v[2];

        //Monaghan artificial viscosity.
        //dr0..2 are the UNIT vector rhat = (r_i - r_j)/|r_i - r_j| and dv0..2 are
        //(v_j - v_i), so with vdotrhat = (v_j - v_i).rhat the standard dot product
        //is v_ij . r_ij = (v_i - v_j).(r_i - r_j) = -normdr*vdotrhat. The pair is
        //approaching exactly when that is negative, i.e. when vdotrhat > 0.
        double hbar_ij = 0.5 * (body[i].h + body[neigh].h); //also used by the viscosity below
        double pi_ij = 0.0;
        double vdotrhat = dv0 * dr0 + dv1 * dr1 + dv2 * dr2;
        if(av_alpha > 0.0 && vdotrhat > 0.0) { //approaching pairs only
          double cbar = 0.5 * (body[i].cvel + body[neigh].cvel);
          double rhobar = 0.5 * (body[i].density + body[neigh].density);
          double mu = -hbar_ij * normdr * vdotrhat / (normdr * normdr + av_eps * hbar_ij * hbar_ij); //<0 here
          pi_ij = (-av_alpha * cbar * mu + av_beta * mu * mu) / rhobar; //>=0
        }

        //pressure (+ artificial viscosity, which enters identically)
        double press_term = prhoi + prhoj + pi_ij;
        double dwi = dkernel_cubic(body[i].h, normdr);
        double dwj = dkernel_cubic(body[neigh].h, normdr);

        ai0 += -body[i].density * press_term * body[neigh].mass * dwi * dr0;
        ai1 += -body[i].density * press_term * body[neigh].mass * dwi * dr1;
        ai2 += -body[i].density * press_term * body[neigh].mass * dwi * dr2;

        sum[3 * neigh + 0] += body[neigh].density * press_term * body[i].mass * dwj * dr0;
        sum[3 * neigh + 1] += body[neigh].density * press_term * body[i].mass * dwj * dr1;
        sum[3 * neigh + 2] += body[neigh].density * press_term * body[i].mass * dwj * dr2;

        //Physical viscosity, Morris et al. (1997).
        //This replaces the Mueller form, which needed a THIRD kernel family
        //(DDkernel_vis, since removed) purely to supply a Laplacian. Morris builds the same
        //Laplacian out of the first derivative of the kernel already in use --
        //(r . grad W)/(r^2 + eta^2) is the Brookshaw estimator -- so the whole
        //solver now differentiates one and only one W.
        //Coefficient note: Morris carries (mu_i + mu_j), NOT the average
        //0.5*(mu_i + mu_j) the Mueller form used. That is not a doubling: the
        //Brookshaw Laplacian carries a compensating factor of 2, and for uniform
        //mu both forms reduce to (mu/rho) grad^2 v.
        //The neighbour's mass m_j is part of the term:
        //  a_i = sum_j m_j (mu_i + mu_j) / (rho_i rho_j) (r . grad W)/(r^2 + eta^2) v_ij
        //(rho_i is divided out after the loop). It used to be missing, which
        //made the viscosity 1/m_j times too strong: ~26x for petroleum and ~10x
        //for water at their old particle masses, and not the same factor for
        //the two phases.
        double visc_ij = (body[i].mu + body[neigh].mu) * normdr / (normdr * normdr + av_eps * hbar_ij * hbar_ij);
        double visc = body[neigh].mass * visc_ij / body[neigh].density;
        //dwi <= 0, so -visc*dwi >= 0 and the term drives v_i toward v_j: dissipative.
        ai0 += -visc * dwi * dv0;
        ai1 += -visc * dwi * dv1;
        ai2 += -visc * dwi * dv2;

        double viscj = body[i].mass * visc_ij / body[i].density;
        sum[3 * neigh + 0] += viscj * dwj * dv0;
        sum[3 * neigh + 1] += viscj * dwj * dv1;
        sum[3 * neigh + 2] += viscj * dwj * dv2;

        //Surface tension

        if(body[i].phase == body[neigh].phase) {
          normnormalj = sqrt(body[neigh].normal[0] * body[neigh].normal[0] + body[neigh].normal[1] * body[neigh].normal[1] + body[neigh].normal[2] * body[neigh].normal[2]);

          if(normnormali > body[i].threshold) {
            double ddk = ddkernel_cubic(body[i].h, normdr);
            double fx = -body[i].sigma * body[i].normal[0] * body[neigh].mass * ddk / (normnormali * body[neigh].density);
            double fy = -body[i].sigma * body[i].normal[1] * body[neigh].mass * ddk / (normnormali * body[neigh].density);
            double fz = -body[i].sigma * body[i].normal[2] * body[neigh].mass * ddk / (normnormali * body[neigh].density);
            //fx..fz are density-premultiplied like every term in this loop (divided
            //by body[i].density at the end), so the acceleration cap is too
            double fmag = sqrt(fx * fx + fy * fy + fz * fz);
            double fmax = surface_tension_amax * body[i].density;
            if(fmag > fmax) {
              double scale = fmax / fmag;
              fx *= scale;
              fy *= scale;
              fz *= scale;
            }
            ai0 += fx;
            ai1 += fy;
            ai2 += fz;
          }
          if(normnormalj > body[neigh].threshold) {
            //same CSF formula as the i side above with i and j swapped (this used to
            //have the opposite sign, so a particle's surface tension depended on
            //whether each neighbour had a lower or a higher index)
            double ddk = ddkernel_cubic(body[neigh].h, normdr);
            double fx = -body[neigh].sigma * body[neigh].normal[0] * body[i].mass * ddk / (normnormalj * body[i].density);
            double fy = -body[neigh].sigma * body[neigh].normal[1] * body[i].mass * ddk / (normnormalj * body[i].density);
            double fz = -body[neigh].sigma * body[neigh].normal[2] * body[i].mass * ddk / (normnormalj * body[i].density);
            double fmag = sqrt(fx * fx + fy * fy + fz * fz);
            double fmax = surface_tension_amax * body[neigh].density; //j's share is divided by j's density
            if(fmag > fmax) {
              double scale = fmax / fmag;
              fx *= scale;
              fy *= scale;
              fz *= scale;
            }
            sum[3 * neigh + 0] += fx;
            sum[3 * neigh + 1] += fy;
            sum[3 * neigh + 2] += fz;
          }
        } else {
          //Interfacial repulsion between unlike phases: -dkernel_cubic is >=0 for
          //normdr in [0,h] and vanishes smoothly at h, giving a short-range push
          //apart that keeps the two phases from interpenetrating/mixing
          ai0 += sigma_interphase * body[neigh].mass * (-dwi) * dr0 / body[neigh].density;
          ai1 += sigma_interphase * body[neigh].mass * (-dwi) * dr1 / body[neigh].density;
          ai2 += sigma_interphase * body[neigh].mass * (-dwi) * dr2 / body[neigh].density;

          sum[3 * neigh + 0] += -sigma_interphase * body[i].mass * (-dwj) * dr0 / body[i].density;
          sum[3 * neigh + 1] += -sigma_interphase * body[i].mass * (-dwj) * dr1 / body[i].density;
          sum[3 * neigh + 2] += -sigma_interphase * body[i].mass * (-dwj) * dr2 / body[i].density;
        }
      }

      //friction or damping. Everything accumulated in this loop is divided by
      //density below, so the density premultiply is what makes `friction` an
      //actual damping rate a = -friction*v. Without it the effective rate is
      //friction/density ~ 1e-3 1/s for water (tau ~ 1000 s, longer than the whole
      //run) and the two phases damp at different rates.
      ai0 += -friction * body[i].v[0] * body[i].density;
      ai1 += -friction * body[i].v[1] * body[i].density;
      ai2 += -friction * body[i].v[2] * body[i].density;

      //gravity
      ai2 += -9.82 * body[i].density;

      //buoyancy (disabled: buoyancy==0, see the constant's definition)
      ai2 += body[i].buoyancy * (body[i].density - body[i].rho0) * (-9.82);

      //boundary repulsion: smooth push-back as a particle nears a wall, integrated
      //through the same leapfrog scheme as gravity/pressure (note the density
      //premultiply here matches gravity/buoyancy above, since everything in this
      //loop gets divided by density below)
      if(!periodic_x) //no x walls when x is periodic
        ai0 += (wall_repulsion(body[i].r[0] - limit.boundary_x[0], boundary_r0, boundary_D) - wall_repulsion(limit.boundary_x[1] - body[i].r[0], boundary_r0, boundary_D)) * body[i].density;
      ai1 += (wall_repulsion(body[i].r[1] - limit.boundary_y[0], boundary_r0, boundary_D) - wall_repulsion(limit.boundary_y[1] - body[i].r[1], boundary_r0, boundary_D)) * body[i].density;
      ai2 += (wall_repulsion(body[i].r[2] - limit.boundary_z[0], boundary_r0, boundary_D) - wall_repulsion(limit.boundary_z[1] - body[i].r[2], boundary_r0, boundary_D)) * body[i].density;
      double frock[3];
      rock_force(body[i].r, boundary_r0, boundary_D, frock, body[i].nearby_rocks); //rocks repel like the walls, see rocks.h
      ai0 += frock[0] * body[i].density;
      ai1 += frock[1] * body[i].density;
      ai2 += frock[2] * body[i].density;
      if(rock_no_slip) { //drag along the nearby rock faces, see NoSlipTable
        const NoSlipTable &table = no_slip[body[i].phase];
        const double *v = body[i].v;
        const double rho = body[i].density;
        for_each_rock_face(body[i].r, body[i].nearby_rocks, [&](double d, const double *n) {
          double c = table(d) / rho;
          if(c == 0.0) return;
          double vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
          ai0 -= c * (v[0] - vn * n[0]);
          ai1 -= c * (v[1] - vn * n[1]);
          ai2 -= c * (v[2] - vn * n[2]);
        });
      }

      sum[3 * i + 0] += ai0;
      sum[3 * i + 1] += ai1;
      sum[3 * i + 2] += ai2;
    }
  }
#pragma omp parallel for
  for(int i = 0; i < N; i++) {
    for(int j = 0; j < 3; j++) {
      body[i].a[j] = thread_sum(3 * i + j) / body[i].density;
    }
  }
}

void use_boundaries(Particle &body, Boundaries &limit) {
  //cube
  //Safety net for anything that still tunnels through a wall. This clamps the
  //particle onto the wall and removes the inward normal velocity, so it is
  //strictly dissipative. The previous version mirrored the particle to +d and
  //flipped v, which teleported it from outside (where wall_repulsion was 0)
  //into the repulsion field, creating D*r0/3 ~ 25 J/kg out of nothing -- about
  //7 m/s of free velocity per event. The smooth wall_repulsion above does the
  //real work; this should almost never fire.
  if(periodic_x) {
    body.r[0] = wrap_x(body.r[0]); //periodic: wrap instead of clamping
  } else if(body.r[0] < limit.boundary_x[0]) {
    body.r[0] = limit.boundary_x[0];
    if(body.v[0] < 0.0) body.v[0] = 0.0;
  } else if(body.r[0] > limit.boundary_x[1]) {
    body.r[0] = limit.boundary_x[1];
    if(body.v[0] > 0.0) body.v[0] = 0.0;
  }
  if(body.r[1] < limit.boundary_y[0]) {
    body.r[1] = limit.boundary_y[0];
    if(body.v[1] < 0.0) body.v[1] = 0.0;
  }
  if(body.r[1] > limit.boundary_y[1]) {
    body.r[1] = limit.boundary_y[1];
    if(body.v[1] > 0.0) body.v[1] = 0.0;
  }
  if(body.r[2] < limit.boundary_z[0]) {
    body.r[2] = limit.boundary_z[0];
    if(body.v[2] < 0.0) body.v[2] = 0.0;
  }
  if(body.r[2] > limit.boundary_z[1]) {
    body.r[2] = limit.boundary_z[1];
    if(body.v[2] > 0.0) body.v[2] = 0.0;
  }
  rock_clamp(body.r, body.v, body.nearby_rocks); //same safety net for the rocks, see rocks.h
}

void initialize(Particle *body, Boundaries &limit, InitialState state) {
  const double dim = box_dim;
  //Ceiling at 2*dim: the fluid occupies the lower half, so it has a real free
  //surface to relieve the inward push of the wall repulsion. At zheight==dim it
  //exactly fills the box and the boundary force can only compress it; at
  //drop_z+0.5 it had 5.5x its own volume to spread into. A rock bed fills the
  //box up to the ceiling instead (see box_dim).
  double zheight = 2.0 * dim;
  if(n_drop > 0 && (drop_phase == 1 ? n_water : n_petroleum) == 0) {
    cerr << "initialize: the drop's phase has no particles (n_water or n_petroleum is 0), so it has no particle mass; change drop_phase" << endl;
    exit(1);
  }
  if(rock_mode == RockMode::bed && n_drop > 0) {
    cerr << "initialize: the rock bed fills the box up to the ceiling, so there is no room for a drop; set drop_shape = DropShape::none" << endl;
    exit(1);
  }
  if(state == InitialState::file && n_drop > 0) {
    //raise the ceiling clear of the drop: its own top, plus a few smoothing
    //lengths so the ceiling repulsion is not touching it at release
    zheight = drop_z + drop_radius_cells * s_drop + 4.0 * h_max_ref;
  }
  limit.set_boundaries(dim, zheight);
  no_slip[1].build(h_water_ref, mu_water, rho_water);
  no_slip[2].build(h_petroleum_ref, mu_petroleum, rho_petroleum);
  //the rocks act on particles up to the repulsion range, or a smoothing length for the drag
  double rock_range = rock_no_slip ? max(boundary_r0, h_max_ref) : boundary_r0;
  setup_rocks(dim, zheight, frame_every, rock_range); //after set_boundaries: needs box_Lx for the periodic distances
  initial_cond(state, body);
}

void verlet(Particle *body, Boundaries &limit, double dt, unsigned int cycle) {
  if(cycle == 1) {
#pragma omp parallel for
    for(int i = 0; i < N; i++) {
      for(int j = 0; j < 3; j++) {
        body[i].v[j] += 0.5 * dt * body[i].a[j];
        body[i].r[j] += dt * body[i].v[j];
      }
      body[i].r[0] = wrap_x(body[i].r[0]); //periodic x: keep positions inside one period for the grid
    }
  }
  if(cycle == 2) {
#pragma omp parallel for
    for(int i = 0; i < N; i++) {
      for(int j = 0; j < 3; j++) {
        body[i].v[j] += 0.5 * dt * body[i].a[j];
      }
      use_boundaries(body[i], limit);
      //density is not reset here: press_calc overwrites it at the start of the
      //next step anyway, and zeroing it made the value unusable for diagnostics
    }
  }
}

//Reorders the particles by grid cell (x fastest, then y, then z, as the cells
//are numbered in press_calc()), so particles that are neighbours in space are
//also close in memory and the pair loops hit the cache instead of RAM. Only the
//storage order changes: write_frame() writes in id order, so the frames are
//unaffected apart from rounding, since the sums now run in another order.
void sort_by_cell(vector<Particle> &particles) {
  double lo[3] = {particles[0].r[0], particles[0].r[1], particles[0].r[2]};
  double hi[3] = {lo[0], lo[1], lo[2]};
  double hmax = 0.0;
  for(int k = 0; k < N; k++) {
    for(int j = 0; j < 3; j++) {
      lo[j] = min(lo[j], particles[k].r[j]);
      hi[j] = max(hi[j], particles[k].r[j]);
    }
    hmax = max(hmax, particles[k].h);
  }
  int nx = (int)((hi[0] - lo[0]) / hmax) + 1;
  int ny = (int)((hi[1] - lo[1]) / hmax) + 1;
  vector<long> key(N);
  for(int k = 0; k < N; k++) {
    long cx = (long)((particles[k].r[0] - lo[0]) / hmax);
    long cy = (long)((particles[k].r[1] - lo[1]) / hmax);
    long cz = (long)((particles[k].r[2] - lo[2]) / hmax);
    key[k] = cx + nx * (cy + (long)ny * cz);
  }
  vector<int> order(N);
  for(int k = 0; k < N; k++) order[k] = k;
  stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b]; });
  vector<Particle> sorted;
  sorted.reserve(N);
  for(int k = 0; k < N; k++) sorted.push_back(std::move(particles[order[k]]));
  particles.swap(sorted);
}

//Startup summary: particles and rest volume (sum of mass/rho0) per phase,
//counted from the particles themselves, so the drop is included in its phase
void print_phases(Particle *body) {
  int count[3] = {0, 0, 0};
  double volume[3] = {0.0, 0.0, 0.0};
  for(int i = 0; i < N; i++) {
    count[body[i].phase]++;
    volume[body[i].phase] += body[i].mass / body[i].rho0;
  }
  cout << "water:     " << count[1] << " particles, volume " << volume[1] << " m^3" << endl;
  cout << "petroleum: " << count[2] << " particles, volume " << volume[2] << " m^3" << endl;
  if(rock_mode == RockMode::bed) {
    cout << "bed pores: " << bed_pore_volume << " m^3 (porosity " << bed_porosity_built << "), fluid: " << volume[1] + volume[2] << " m^3" << endl;
  }
  if(n_drop > 0)
    cout << "  (including the drop: " << n_drop << " " << (drop_phase == 1 ? "water" : "petroleum") << " particles)" << endl;
}

//The well (see use_well): removes every particle inside its open section and
//counts it. The last particle takes the removed one's place, so body[0 .. N-1]
//stays contiguous; the order is restored by the next sort_by_cell.
void produce(vector<Particle> &particles) {
  const double r2 = well_radius * well_radius;
  for(int k = 0; k < N;) {
    const Particle &p = particles[k];
    double dx = min_image_x(p.r[0] - well_x), dy = p.r[1] - well_y;
    if(p.r[2] >= well_top || dx * dx + dy * dy >= r2) {
      k++;
      continue;
    }
    n_produced[p.phase]++;
    vol_produced[p.phase] += p.mass / p.rho0;
    if(k != N - 1) particles[k] = std::move(particles[N - 1]);
    particles.pop_back();
    N--;
  }
}

//one row of production.csv per frame
void write_production(ofstream &out, int ts) {
  out << ts * dt << "," << n_produced[2] << "," << vol_produced[2] << ","
      << n_produced[1] << "," << vol_produced[1] << "," << N << endl;
}

void write_frame(Particle *body, int count) {
  string name;
  stringstream convert; // stringstream used for the conversion
  ofstream file;
  double kinetic = 0.0;
  double zsum1 = 0.0, zsum2 = 0.0;
  double rhosum = 0.0; //mean density: should sit near rho0 once settled
  int n1 = 0, n2 = 0;

  convert << setfill('0') << setw(3) << count << ".dat"; //add the value of Number to the characters in the stream
  name = convert.str();

  //body[] is in cell order (sort_by_cell); visit it in id order so every frame
  //lists the particles in the same order. Produced particles are missing, so
  //a frame has N rows, fewer as the well produces.
  vector<int> at(n_initial, -1);
  for(int k = 0; k < N; k++) at[body[k].id] = k;
  file.open(name.c_str());
  for(int n = 0; n < n_initial; n++) {
    int i = at[n];
    if(i < 0) continue; //produced
    kinetic += body[i].kin_energy();
    rhosum += body[i].density / body[i].rho0;
    if(body[i].phase == 1) {
      zsum1 += body[i].r[2];
      n1++;
    } else {
      zsum2 += body[i].r[2];
      n2++;
    }
    file << body[i].r[0] << ", " << body[i].r[1] << ", " << body[i].r[2] << ", " << body[i].v[0] << ", " << body[i].v[1] << ", " << body[i].v[2] << ", " << body[i].phase << '\n'; //not endl: that flushes every line
  }
  file << '\n';
  file.close();
  cout << count << "   KE=" << kinetic << "   rho/rho0=" << rhosum / N
       << "   water_z=" << (n1 ? zsum1 / n1 : 0.0) << "   petroleum_z=" << (n2 ? zsum2 / n2 : 0.0);
  if(use_well)
    cout << "   produced=" << n_produced[2] << " petroleum (" << vol_produced[2] << " m^3, "
         << 100.0 * vol_produced[2] / vol_petroleum << "%)";
  cout << endl;
}

int main() {
  vector<Particle> particles(N);
  Particle *liquid = particles.data();
  Boundaries limit;
  int count = 0;
  //cube puts the particles on lattices at each phase's rest spacing, filling
  //the box (and the pores of a rock bed) from the floor up, so the run starts at
  //rest density everywhere. file reads 000.data, a settled n_water+n_petroleum
  //state (see InitialState).
  initialize(liquid, limit, InitialState::file); //file, cube or layered
  for(int i = 0; i < N; i++) particles[i].id = i;
  print_phases(liquid);
  //production.csv: what the well has produced so far, one row per frame
  ofstream production;
  if(use_well) {
    production.open("production.csv");
    production << "time_s,petroleum_produced,petroleum_volume_m3,water_produced,water_volume_m3,particles_left" << endl;
  }
  for(int ts = 0; ts < n_steps; ts++) {
    if(N == 0) {
      cout << "the well has produced every particle: stopping" << endl;
      break;
    }
    if(ts % sort_every == 0) {
      sort_by_cell(particles);
      liquid = particles.data(); //the storage moved
    }
    if(ts <= cvel_ramp_steps) { //constant after the ramp, so skip the loop
      double cvel_frac = (ts < cvel_ramp_steps) ? (double)ts / cvel_ramp_steps : 1.0;
#pragma omp parallel for
      for(int i = 0; i < N; i++) liquid[i].ramp_cvel(cvel_frac);
    }
    rock_grow(ts); //rocks grow in over the first steps, see rocks.h
    verlet(liquid, limit, dt, 1);
    forces(liquid, limit);
    verlet(liquid, limit, dt, 2);
    if(use_well) {
      produce(particles);
      liquid = particles.data();
    }
    if(ts % frame_every == 0) {
      count++;
      write_frame(liquid, count);
      if(use_well) write_production(production, ts);
    }
  }
}
