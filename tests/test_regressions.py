"""Offline regression tests: real bundled grids, tiny local FITS files and a localhost server."""

import functools
import http.server
import threading

import bs4
import numpy as np
import pytest
from astropy.io import fits

from phoenix4all.net.http import DownloadError, download_to_directory, parse
from phoenix4all.sources import HiResFitsSource, SVOSource, SynphotSource
from phoenix4all.sources.core import (
    InterpolationBoundaryError,
    NoAvailableDataError,
    PhoenixDataFile,
    UnknownInterpolationModeError,
    compute_weights,
    construct_phoenix_dataframe,
    find_nearest_points,
)
from phoenix4all.sources.hiresfits import BASE_MODEL, load_directory_from_cache
from phoenix4all.sources.svo import (
    convert_filename_to_datafile,
    create_filename,
    list_available_models,
    list_datasets_from_url,
    load_available_data_from_cache,
)


def weights(datafiles, **params):
    df = construct_phoenix_dataframe(datafiles)
    return compute_weights(find_nearest_points(df, **params), **params)


def datafile(teff, logg, name="f"):
    return PhoenixDataFile(teff=teff, logg=logg, feh=0.0, alpha=0.0, filename=name)


@pytest.fixture(scope="module")
def hires_grid():
    return load_directory_from_cache()


@pytest.mark.parametrize("teff", [5778, 7040, 12100])
def test_weights_bracket_target_on_uneven_grid(hires_grid, teff):
    found = weights(hires_grid, teff=teff, logg=4.44, feh=0.0, alpha=0.0)
    assert sum(w.weight for w in found) == pytest.approx(1)
    assert sum(w.weight * w.teff for w in found) == pytest.approx(teff)
    assert sum(w.weight * w.logg for w in found) == pytest.approx(4.44)


def test_weights_with_grid_gap():
    # No (6000, 4.0) model
    found = weights(
        [datafile(5000, 4.0), datafile(5000, 5.0), datafile(6000, 5.0)], teff=5500, logg=4.5, feh=0, alpha=0
    )
    assert sum(w.weight for w in found) == pytest.approx(1)
    assert sum(w.weight * w.teff for w in found) == pytest.approx(5500)


def test_weights_count_duplicate_model_once():
    found = weights([datafile(5000, 4.0, "a"), datafile(5000, 4.0, "b")], teff=5000, logg=4.0, feh=0, alpha=0)
    assert [(w.filename, w.weight) for w in found] == [("a", 1.0)]


def test_svo_cache_has_logg_and_alpha():
    assert {d.logg for d in load_available_data_from_cache("Kurucz2003")} == set(np.arange(0, 5.5, 0.5))
    assert len({d.alpha for d in load_available_data_from_cache("coelho_sed")}) > 1


@pytest.mark.parametrize(("logg_header", "alpha_header"), [("Logg", "Alpha"), ("Log(g)", "[alpha/Fe]")])
def test_svo_table_parsing(mocker, logg_header, alpha_header):
    def row(teff, link):
        cells = [teff, "4.5", "-0.5", "0.4", f"<a href='{link}'>ASCII</a>", "", ""]
        return "<tr>" + "".join(f"<td class='tabfld'>{c}</td>" for c in cells) + "</tr>"

    header = "".join(f"<td class='tabcab'>{h}</td>" for h in ["Teff", logg_header, "Metallicity", alpha_header])
    table = f"<table><tr>{header}</tr>{row(5000, 'one')}{row(5100, 'two')}</table>"
    mocker.patch("requests.post").return_value.text = f"<table><tr><td>{table}</td></tr></table>"

    assert list_datasets_from_url("Kurucz2003", "http://mirror.test/") == [
        PhoenixDataFile(teff=t, logg=4.5, feh=-0.5, alpha=0.4, filename=f"http://mirror.test/{link}")
        for t, link in [(5000, "one"), (5100, "two")]
    ]


def test_svo_local_folder_without_model_name(tmp_path):
    name = create_filename("atmo2020_ceq", datafile(100000, 4.5))
    (tmp_path / name).write_text("1000 1.0\n2000 2.0\n")
    assert convert_filename_to_datafile(tmp_path / name, "atmo2020_ceq").teff == 100000
    assert [m.id for m in list_available_models(path=tmp_path)] == ["atmo2020_ceq"]
    source = SVOSource(path=tmp_path)
    assert source.model_name == "atmo2020_ceq"
    assert source.spectrum(100000, 4.5)[1].value.tolist() == [1.0, 2.0]


@pytest.mark.parametrize(("model", "factor"), [("coelho_sed", np.pi), ("coelho_highres", np.pi), ("Kurucz2003", 1)])
def test_svo_per_steradian_models_scaled_to_flux(tmp_path, model, factor):
    (tmp_path / create_filename(model, datafile(5000, 4.5))).write_text("1000 1.0\n2000 2.0\n")
    flux = SVOSource(path=tmp_path, model_name=model).spectrum(5000, 4.5)[1]
    assert flux.value == pytest.approx(np.array([1.0, 2.0]) * factor)


def test_svo_named_model_does_not_query_model_list(mocker):
    mocker.patch("requests.get", side_effect=AssertionError("network used"))
    mocker.patch("phoenix4all.sources.svo.load_file", return_value=([1], [1]))
    SVOSource(model_name="bt-settl-cifist", interpolation_mode="nearest")


def test_svo_download_defaults_to_first_model(mocker, tmp_path):
    mocker.patch(
        "requests.get"
    ).return_value.text = "<select name='reqmodels[]'><option value='cond00'>C</option></select>"
    download = mocker.patch("phoenix4all.sources.svo.download_model")
    SVOSource.download_model(tmp_path, teff=5000, logg=4.5, feh=0.0)
    assert download.call_args.kwargs["model_id"] == "cond00"


def test_hiresfits_local_folder(tmp_path):
    fits.PrimaryHDU(np.linspace(500, 900, 5)).writeto(tmp_path / f"WAVE_{BASE_MODEL}.fits")
    fits.PrimaryHDU(np.full(5, 7.0)).writeto(tmp_path / f"lte05000-4.50-0.0.{BASE_MODEL}-HiRes.fits")
    wave, flux = HiResFitsSource(path=tmp_path).spectrum(5000, 4.5)
    assert wave[0].value == 500
    assert (flux.value == 7).all()


@pytest.fixture
def synphot_grid(tmp_path):
    """A two temperature grid where flux = teff + 10 * logg."""
    root = tmp_path / "served"
    (root / "phoenixm00").mkdir(parents=True)
    rows = []
    for teff in (5000, 5100):
        columns = [fits.Column("WAVELENGTH", "D", array=np.linspace(1e3, 1e4, 5))]
        for logg in (40, 45):
            columns.append(fits.Column(f"g{logg}", "D", array=np.full(5, float(teff + logg))))
            rows.append((f"{teff},0.0,{logg / 10}", f"phoenixm00/phoenixm00_{teff}.fits[g{logg}]"))
        fits.BinTableHDU.from_columns(columns).writeto(root / f"phoenixm00/phoenixm00_{teff}.fits")
    index, names = zip(*rows)
    fits.BinTableHDU.from_columns([
        fits.Column("INDEX", "40A", array=index),
        fits.Column("FILENAME", "60A", array=names),
    ]).writeto(root / "catalog.fits")
    return root


@pytest.fixture
def server(synphot_grid):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(synphot_grid))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{httpd.server_port}/"
        httpd.shutdown()


def test_synphot_download_then_load(server, tmp_path):
    out = tmp_path / "out"
    downloaded = SynphotSource.download_model(out, teff="all", logg="all", feh=0.0, base_url=server, progress=False)
    assert {str(p.relative_to(out)) for p in downloaded} == {
        "catalog.fits",
        "phoenixm00/phoenixm00_5000.fits",
        "phoenixm00/phoenixm00_5100.fits",
    }
    # Also covers a grid that does not contain logg=0
    assert SynphotSource(path=out).spectrum(5050, 4.25)[1].value == pytest.approx(5050 + 42.5)


def test_failed_download_raises(server, tmp_path):
    with pytest.raises(DownloadError, match=r"missing\.fits"):
        download_to_directory(
            [server + "catalog.fits", server + "missing.fits"], [tmp_path / "ok.fits", tmp_path / "missing.fits"]
        )
    assert (tmp_path / "ok.fits").exists()


def test_planck_only_used_when_asked(synphot_grid):
    source = SynphotSource(path=synphot_grid)
    for teff, nearest in ((3000, 5045), (9000, 5145)):
        with pytest.raises(InterpolationBoundaryError):
            source.spectrum(teff, 4.5, bounds_error=True)
        assert source.spectrum(teff, 4.5, bounds_error=False)[1].value == pytest.approx(nearest)
        assert source.spectrum(teff, 4.5, use_planck=True)[1][0].value != pytest.approx(nearest)


def test_interpolation_mode_validation(synphot_grid):
    SynphotSource(path=synphot_grid, interpolation_mode="nearest")
    with pytest.raises(UnknownInterpolationModeError):
        SynphotSource(path=synphot_grid, interpolation_mode="cubic")


def test_empty_folder_reports_no_data(tmp_path):
    with pytest.raises(NoAvailableDataError):
        SVOSource(path=tmp_path, model_name="bt-settl")


@pytest.mark.parametrize(("size", "expected"), [("5M", 5 * 1024**2), ("-", None)])
def test_parse_table_listing_size(size, expected):
    html = (
        "<table><tr><th>Name</th><th>Last modified</th><th>Size</th></tr>"
        f"<tr><td><a href='a.fits'>a.fits</a></td><td>2013-01-02 10:00</td><td>{size}</td></tr></table>"
    )
    _, listing = parse(bs4.BeautifulSoup(html, "html.parser"))
    assert [(f.name, f.size) for f in listing] == [("a.fits", expected)]


@pytest.mark.parametrize(("metallicity", "feh"), [(1.0, 0.0), (10.0, 1.0)])
def test_taurex_metallicity_is_solar_units(mocker, metallicity, feh):
    pytest.importorskip("taurex")
    from astropy import units as u

    from phoenix4all.taurex import Phoenix4AllStar

    flux = np.ones(2) << u.erg / (u.s * u.cm**2 * u.AA)
    get_spectrum = mocker.patch("phoenix4all.taurex.get_spectrum", return_value=([1e4, 2e4] << u.AA, flux))
    Phoenix4AllStar(metallicity=metallicity).initialize(np.array([6000.0, 8000.0]))
    assert get_spectrum.call_args.kwargs["feh"] == pytest.approx(feh)
    with pytest.raises(ValueError, match="solar units"):
        Phoenix4AllStar(metallicity=0.0).initialize(np.array([6000.0, 8000.0]))
