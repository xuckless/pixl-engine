// The rawtoaces cross-check's driver (Pass 69; dev only, never shipped).
//
// For every camera named on the command line and for the A and D65 lights
// colorfit computes (`colorfit lights`), runs rawtoaces' own spectral
// solver — its white balance, its training XYZ adapted to the ACES white by
// CAT02, its Ceres fit of a 3 × 3 whose rows sum to 1 — and writes what it
// found: the white-balance multipliers, the IDT (white-balanced camera →
// ACES 2065-1), the light's white as rawtoaces computes it, and the IDT
// taken back to XYZ under the light (`camera_to_xyz`: CAT02 from the ACES
// white to the light's, · ACES → XYZ, · IDT, · diag(multipliers)), so
// `tests/colour_accuracy.rs` can place rawtoaces' answer beside colorfit's
// in the harness's own frame.
//
// usage: idt <colour data dir> <lights dir> <out.json> <camera file>…

#include <rawtoaces/rawtoaces_core.h>

#include "core_math.h"
#include "define.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

using rta::core::SpectralData;
using rta::core::SpectralSolver;
using Matrix = std::vector<std::vector<double>>;

static Matrix mul( const Matrix &a, const Matrix &b )
{
    Matrix out( 3, std::vector<double>( 3, 0.0 ) );
    for ( int r = 0; r < 3; r++ )
        for ( int c = 0; c < 3; c++ )
            for ( int k = 0; k < 3; k++ )
                out[r][c] += a[r][k] * b[k][c];
    return out;
}

// The light's white at Y = 1, as `calculate_XYZ` computes it.
static std::vector<double>
white_of( const SpectralData &observer, const SpectralData &illuminant )
{
    const auto &power = illuminant["power"];
    double      y     = ( observer["Y"] * power ).integrate();
    return { ( observer["X"] * power ).integrate() / y,
             1.0,
             ( observer["Z"] * power ).integrate() / y };
}

static bool load( SpectralData &into, const std::string &path )
{
    std::string error;
    if ( !into.load( path, true, &error ) )
    {
        std::cerr << "idt: " << path << ": " << error << std::endl;
        return false;
    }
    return true;
}

int main( int argc, char **argv )
{
    if ( argc < 5 )
    {
        std::cerr << "usage: idt <colour data dir> <lights dir> <out.json> "
                     "<camera file>..."
                  << std::endl;
        return 2;
    }
    const std::string data = argv[1], lights = argv[2], out = argv[3];
    const std::vector<std::pair<std::string, std::string>> fits = {
        { "A", "pixl-a.json" }, { "D65", "pixl-d65.json" }
    };

    const std::vector<double> aces_white(
        rta::core::ACES_white_point_XYZ, rta::core::ACES_white_point_XYZ + 3 );
    Matrix aces_to_xyz( 3, std::vector<double>( 3 ) );
    for ( int r = 0; r < 3; r++ )
        for ( int c = 0; c < 3; c++ )
            aces_to_xyz[r][c] = rta::core::acesrgb_XYZ_3[r][c];

    nlohmann::ordered_json doc;
    doc["generator"] =
        "tools/colorfit/rawtoaces/idt.cpp over rawtoaces 2.2.2's core";
    doc["solver"]         = rta::core::math::has_ceres() ? "Ceres" : "built-in";
    doc["aces_white_xyz"] = aces_white;
    doc["aces_to_xyz"]    = aces_to_xyz;
    doc["cameras"]        = nlohmann::ordered_json::array();

    for ( int i = 4; i < argc; i++ )
    {
        const std::string    file = argv[i];
        nlohmann::ordered_json camera;
        camera["file"] = file;
        for ( const auto &[name, light]: fits )
        {
            SpectralSolver solver;
            if ( !load( solver.camera, data + "/" + file ) ||
                 !load( solver.observer, data + "/cmf_1931.json" ) ||
                 !load( solver.training_data, data + "/training_spectral.json" ) ||
                 !load( solver.illuminant, lights + "/" + light ) )
                return 1;
            const auto white = white_of( solver.observer, solver.illuminant );
            if ( !solver.calculate_WB() || !solver.calculate_transform() )
            {
                std::cerr << "idt: " << file << " under " << name
                          << ": the solver failed" << std::endl;
                return 1;
            }
            const auto &wb  = solver.get_WB_multipliers();
            const auto &idt = solver.transform_matrix;
            Matrix      gains( 3, std::vector<double>( 3, 0.0 ) );
            for ( int c = 0; c < 3; c++ )
                gains[c][c] = wb[c];
            const auto back =
                rta::core::math::calculate_CAT( aces_white, white, false );
            const auto camera_to_xyz =
                mul( back, mul( aces_to_xyz, mul( idt, gains ) ) );

            nlohmann::ordered_json fit;
            fit["light_white_xyz"] = white;
            fit["wb_multipliers"]  = wb;
            fit["idt"]             = idt;
            fit["camera_to_xyz"]   = camera_to_xyz;
            camera[name]           = fit;
        }
        doc["cameras"].push_back( camera );
    }

    std::ofstream o( out );
    o << doc.dump( 2 ) << std::endl;
    if ( !o )
    {
        std::cerr << "idt: cannot write " << out << std::endl;
        return 1;
    }
    return 0;
}
