import abc
import enum
import pathlib
from dataclasses import asdict, dataclass
from typing import Callable, Literal, Optional

import numpy as np
import pandas as pd
from astropy import units as u

from ..log import debug_function
from ..radiative import planck


class InterpolationMode(str, enum.Enum):
    NEAREST = "nearest"
    LINEAR = "linear"


class UnknownInterpolationModeError(ValueError):
    def __init__(self, mode: str):
        super().__init__(f"Unknown interpolation mode: {mode}")


class InterpolationBoundaryError(ValueError):
    def __init__(self, param: str, value: float, bounds: tuple[float, float]):
        super().__init__(f"Parameter {param} with value {value} is out of bounds {bounds}")


class NoAvailableDataError(ValueError):
    def __init__(self):
        super().__init__("No available data found for the specified parameters.")


class ModelNotFoundError(ValueError):
    def __init__(self, model_name: str):
        super().__init__(f"Model '{model_name}' not found in the available models.")


@dataclass
class PhoenixDataFile:
    """Class representing a Phoenix model data file with its parameters."""

    teff: int
    logg: float
    feh: float
    filename: str
    alpha: float


@dataclass
class WeightedPhoenixDataFile(PhoenixDataFile):
    """Class representing a Phoenix model data file with its parameters and interpolation weight."""

    weight: float


DataFileLoader = Callable[[PhoenixDataFile], tuple[u.Quantity, u.Quantity]]

FilterType = Optional[tuple[float, float] | float | u.Quantity | Literal["all"]]


@debug_function
def construct_phoenix_dataframe(datafile_list: list[PhoenixDataFile]) -> pd.DataFrame:
    """Construct a DataFrame from a list of PhoenixDataFile instances."""

    serialised_data = [asdict(datafile) for datafile in datafile_list]
    df = pd.DataFrame(serialised_data)
    # df.set_index(["teff", "logg", "feh", "alpha"], inplace=True)
    return df


def _bracket(values: pd.Series, target: float) -> list[float]:
    """Return the grid values either side of target: one if it is on the grid or outside its range, otherwise two."""
    below, above = values[values <= target], values[values >= target]
    return sorted({*([below.max()] if len(below) else []), *([above.min()] if len(above) else [])})


def _select_bracket(df: pd.DataFrame, targets: list[tuple[str, float]]) -> pd.DataFrame:
    # Bracket each parameter within the branch chosen so far, as grids do not have every combination of parameters.
    if not targets:
        return df
    (param, target), *rest = targets
    return pd.concat([_select_bracket(df[df[param] == v], rest) for v in _bracket(df[param], target)])


def _bracket_weights(df: pd.DataFrame, targets: list[tuple[str, float]]) -> dict:
    # Each branch's weights sum to 1, so the total does too, even where the grid has gaps.
    if not targets:
        return {df.index[0]: 1.0}  # models listed twice at one grid point must only count once
    (param, target), *rest = targets
    bracket = _bracket(df[param], target)
    upper = (target - bracket[0]) / (bracket[1] - bracket[0]) if len(bracket) == 2 else 0.0
    return {
        idx: branch_weight * weight
        for value, branch_weight in zip(bracket, (1 - upper, upper))
        for idx, weight in _bracket_weights(df[df[param] == value], rest).items()
    }


@debug_function
def find_nearest_points(df: pd.DataFrame, teff: int, logg: float, feh: float, alpha: float = 0.0) -> pd.DataFrame:
    """Find the nearest grid points in the DataFrame to the specified parameters.

    Args:
        df: DataFrame with MultiIndex (teff, logg, feh, alpha) and a 'filename' column.
        teff: Effective temperature to match.
        logg: Surface gravity to match.
        feh: Metallicity to match.
        alpha: Alpha element enhancement to match (default is 0.0).
    Returns:
        DataFrame with the nearest grid points and their filenames.

    """
    return _select_bracket(df, [("teff", teff), ("logg", logg), ("feh", feh), ("alpha", alpha)])


@debug_function
def compute_weights(
    nearest_df: pd.DataFrame,
    teff: int,
    logg: float,
    feh: float,
    alpha: float = 0.0,
) -> list[WeightedPhoenixDataFile]:
    """Compute interpolation weights for the nearest grid points and attach to the DataFrame.

    Args:
        nearest_df: DataFrame with the nearest grid points and their filenames.
        teff: Effective temperature to match.
        logg: Surface gravity to match.
        feh: Metallicity to match.
        alpha: Alpha element enhancement to match (default is 0.0).
    Returns:
        Dataframe with an additional 'weight' column for interpolation.
    """
    weights = _bracket_weights(nearest_df, [("teff", teff), ("logg", logg), ("feh", feh), ("alpha", alpha)])

    nearest_df = nearest_df.copy()
    weighted_datafile = []
    nearest_df["weight"] = pd.Series(weights)
    for _, row in nearest_df.iterrows():
        if row["weight"] > 0:
            weighted_datafile.append(
                WeightedPhoenixDataFile(
                    teff=row["teff"],
                    logg=row["logg"],
                    feh=row["feh"],
                    alpha=row["alpha"],
                    filename=row["filename"],
                    weight=row["weight"],
                )
            )
    return weighted_datafile


@debug_function
def find_nearest_datafile(df: pd.DataFrame, teff: int, logg: float, feh: float, alpha: float = 0.0) -> PhoenixDataFile:
    """Find the single nearest data file in the DataFrame to the specified parameters.

    Args:
        df: DataFrame with MultiIndex (teff, logg, feh, alpha) and a 'filename' column.
        teff: Effective temperature to match.
        logg: Surface gravity to match.
        feh: Metallicity to match.
        alpha: Alpha element enhancement to match (default is 0.0).
    Returns:
        PhoenixDataFile instance with the nearest grid point and its filename.
    """

    # Compute the distance to each point in the DataFrame
    distances = np.sqrt(
        (df["teff"] - teff) ** 2 + (df["logg"] - logg) ** 2 + (df["feh"] - feh) ** 2 + (df["alpha"] - alpha) ** 2
    )
    min_idx = distances.idxmin()
    row = df.loc[min_idx]
    return PhoenixDataFile(
        teff=row["teff"], logg=row["logg"], feh=row["feh"], alpha=row["alpha"], filename=row["filename"]
    )


@debug_function
def compute_weighted_flux(
    weighted_data: list[WeightedPhoenixDataFile],
    file_loader: DataFileLoader,
    *,
    wavelength_grid: Optional[u.Quantity] = None,
) -> tuple[u.Quantity, u.Quantity]:
    """Compute the weighted flux from a list of WeightedPhoenixDataFile instances.

    Args:
        weighted_data: List of WeightedPhoenixDataFile instances with weights and filenames.
    Returns:
        A tuple of (wavelengths, weighted_flux) as astropy Quantities.
    """
    fluxes = []
    wls = []

    for data in weighted_data:
        wl, flux = file_loader(data)

        wls.append(wl)
        fluxes.append(flux * data.weight)

    perform_interpolation = wavelength_grid is not None
    # Check that all wavelength arrays are the same
    if not perform_interpolation:
        for wl in wls[1:]:
            if not np.array_equal(wl, wls[0]):
                smallest_wl = np.argmin([len(w) for w in wls])
                wavelength_grid = wls[smallest_wl]
                perform_interpolation = True
                break
    if perform_interpolation:
        # Interpolate all fluxes to the common wavelength grid
        new_fluxes = []

        for wl, flux in zip(wls, fluxes):
            interp_flux = np.interp(wavelength_grid.value, wl.value, flux.value, left=0.0, right=0.0) << flux.unit
            new_fluxes.append(interp_flux)
        total_flux = sum(new_fluxes)
        return wavelength_grid, total_flux
    else:
        total_flux = sum(fluxes)
        return wls[0], total_flux


@debug_function
def filter_parameter(df: pd.DataFrame, param: str, value: FilterType) -> pd.DataFrame:
    """Filter the DataFrame based on the given parameter and value.

    Args:
        df: DataFrame with MultiIndex (teff, logg, feh, alpha) and a 'filename' column.
        param: Parameter to filter by ('teff', 'logg', 'feh', 'alpha').
        value: Value to filter by. Can be a single value, a tuple specifying a range, or "all".
    Returns:
        Filtered DataFrame.
    """
    if value is None or (isinstance(value, str) and value == "all"):
        return df
    elif isinstance(value, (tuple, list, np.ndarray)) and len(value) == 2:
        return df[df[param].between(value[0], value[1])]
    else:
        return df.loc[df[param] == value]


def test_boundaries(param: str, value: float, bounds: tuple[float, float]):
    if value < bounds[0] or value > bounds[1]:
        raise InterpolationBoundaryError(param, value, bounds)


class PhoenixSource(abc.ABC):
    """Abstract base class for Phoenix model sources."""

    KEY: str = "ignore"

    @classmethod
    def available_models(cls) -> list[str]:
        """Return a list of available model names for this source."""
        return []

    def __init__(
        self,
        path: Optional[pathlib.Path] = None,
        interpolation_mode: InterpolationMode = "linear",
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        """Initialize the Phoenix source.

        Args:
            path: Local path to the model files. If None, models will be downloaded as needed.
            interpolation_mode: Interpolation mode to use ("nearest" or "linear").
            base_url: Optional base URL to download the models from. Defaults to the standard Phoenix STSCI model url.
            model_name: Optional model name to use in the URL if needed.
        Raises:
            ValueError: If an unknown interpolation mode is provided.

        """
        try:
            self.interpolation_mode = InterpolationMode(interpolation_mode)
        except ValueError:
            raise UnknownInterpolationModeError(interpolation_mode) from None

        self.base_url = base_url
        self.model_name = model_name
        self.path = pathlib.Path(path) if path else None

        self.boundaries_cache = None

    @abc.abstractmethod
    def spectral_grid(self) -> Optional[u.Quantity]:
        """Return the wavelength grid if available."""
        raise NotImplementedError

    def __init_subclass__(cls, **kwargs):
        from .registry import register_source as register

        super().__init_subclass__(**kwargs)
        if cls.KEY == "ignore":
            return  # Do not register the base class

        register(cls.KEY, cls)

    @classmethod
    def validate_datafile(cls, directory: pathlib.Path) -> list[bool]:
        """Validate if the file format is correct for this source.

        Given a directory, will check if the files in the directory match the expected format for this source.

        Args:
            directory: Path to the directory containing the model files.

        Returns:
            A list of booleans indicating whether each file is valid for this source.
        """
        raise NotImplementedError

    def metadata(self) -> dict:
        """Return metadata about the Phoenix source."""
        return {}

    def boundaries(self):
        teff = (9999999, -9999999)
        logg = (9999999, -9999999)
        feh = (9999999, -9999999)
        alpha = (9999999, -9999999)
        datafiles = self.list_available_files()
        if not datafiles:
            raise NoAvailableDataError
        for datafile in datafiles:
            teff = (min(teff[0], datafile.teff), max(teff[1], datafile.teff))
            logg = (min(logg[0], datafile.logg), max(logg[1], datafile.logg))
            feh = (min(feh[0], datafile.feh), max(feh[1], datafile.feh))
            alpha = (min(alpha[0], datafile.alpha), max(alpha[1], datafile.alpha))
        return {"teff": teff, "logg": logg, "feh": feh, "alpha": alpha}

    @classmethod
    def download_model(
        cls,
        output_dir: pathlib.Path,
        *,
        teff: FilterType,
        logg: FilterType,
        feh: FilterType,
        alpha: FilterType = 0.0,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        mkdir: bool = True,
        progress: bool = True,
    ) -> pathlib.Path:
        """Download a Phoenix model given the specified parameters.

        Parameters can be either a single value, a tuple specifying a range, or "all" to download all available files for a model.

        Args:
            output_dir: Path to save the downloaded file.
            teff: Effective temperature range/value of the desired model.
            logg: Surface gravity range/value of the desired model.
            feh: Metallicity range/value of the desired model.
            alpha: Alpha element enhancement range/value of the desired model (default is 0.0).
            base_url: Optional base URL to download the model from. Defaults to the standard Phoenix STSCI model url.
            model_name: Optional model name to use in the URL if needed. (Some sources may require this)
            mkdir: Whether to create the output directory if it does not exist.
        Returns:
            Path to the downloaded file.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def list_available_files(self) -> list[PhoenixDataFile]:
        """List available Phoenix model files."""
        pass

    @abc.abstractmethod
    def load_file(self, dataset: PhoenixDataFile) -> tuple[u.Quantity, u.Quantity]:
        """Load the content of a Phoenix model file.

        Args:
            dataset: A PhoenixDataFile instance representing the model to load.
        Returns:
            The content of the model file as a string.
        """
        pass

    def spectrum(
        self,
        teff: int,
        logg: Optional[float] = 0.0,
        feh: Optional[float] = 0.0,
        alpha: float = 0.0,
        bounds_error: bool = True,
        use_planck: bool = False,
    ):
        """Get the spectrum for the specified parameters.

        Args:
            teff: Effective temperature.
            logg: Surface gravity.
            feh: Metallicity.
            alpha: Alpha element enhancement (default is 0.0).
            bounds_error: If True, raise an error if the parameters are out of bounds. If False, clip to the nearest available model.
            use_planck: If True, use a blackbody spectrum if the temperature is out of bounds. Overrides bounds_error for temperature.
        Returns:
            A tuple of (wavelengths, flux) as astropy Quantities.
        """
        boundaries = self.boundaries() if self.boundaries_cache is None else self.boundaries_cache
        self.boundaries_cache = boundaries

        # Temeperature check first
        if use_planck and (teff < boundaries["teff"][0] or teff > boundaries["teff"][1]):
            # We need to get a wavelength grid to return
            # Replace this with a more appropriate wavelength grid if needed
            # possibly based on the nearest model or loading it beforehand
            wav = self.spectral_grid()

            flux = planck(wav, teff << u.K)
            return wav, flux

        if bounds_error:
            test_boundaries("teff", teff, boundaries["teff"])
            test_boundaries("logg", logg, boundaries["logg"])
            test_boundaries("feh", feh, boundaries["feh"])
            test_boundaries("alpha", alpha, boundaries["alpha"])
        else:
            teff = np.clip(teff, boundaries["teff"][0], boundaries["teff"][1])
            logg = np.clip(logg, boundaries["logg"][0], boundaries["logg"][1])
            feh = np.clip(feh, boundaries["feh"][0], boundaries["feh"][1])
            alpha = np.clip(alpha, boundaries["alpha"][0], boundaries["alpha"][1])

        df = construct_phoenix_dataframe(self.list_available_files())
        if self.interpolation_mode == InterpolationMode.NEAREST:
            nearest = find_nearest_points(df, teff=teff, logg=logg, feh=feh, alpha=alpha)
            if nearest.shape[0] == 0:
                raise NoAvailableDataError
            nearest_datafile = find_nearest_datafile(nearest, teff=teff, logg=logg, feh=feh, alpha=alpha)
            wl, flux = self.load_file(nearest_datafile)
            return wl, flux
        elif self.interpolation_mode == InterpolationMode.LINEAR:
            nearest = find_nearest_points(df, teff=teff, logg=logg, feh=feh, alpha=alpha)
            if nearest.shape[0] == 0:
                raise NoAvailableDataError
            weighted_datafiles = compute_weights(nearest, teff=teff, logg=logg, feh=feh, alpha=alpha)
            wl, flux = compute_weighted_flux(weighted_datafiles, self.load_file)
            return wl, flux
        else:
            raise UnknownInterpolationModeError(self.interpolation_mode)
