import math
import typing as t

import numpy as np
import numpy.typing as npt
from astropy import units as u
from taurex.stellar import Star

from phoenix4all import get_spectrum


class Phoenix4AllStar(Star):
    def __init__(
        self,
        temperature: float = 5000,
        radius: float = 1.0,
        distance: float = 1,
        magnitudeK: float = 10.0,
        mass: float = 1.0,
        metallicity: float = 1.0,
        alpha: float = 0.0,
        source: str = "svo",
        interpolation_mode: t.Optional[str] = "linear",
        use_planck: bool = True,
        bounds_error: bool = False,
        path: t.Optional[str] = None,
        model_name: t.Optional[str] = "bt-settl-cifist",
        logg: t.Optional[float] = None,
    ) -> None:
        super().__init__(
            temperature=temperature,
            radius=radius,
            distance=distance,
            magnitudeK=magnitudeK,
            mass=mass,
            metallicity=metallicity,
        )
        self.alpha = alpha
        self.logg_value = None if logg is None else logg

        self.get_spectrum_params = {
            "source": source,
            "interpolation_mode": interpolation_mode,
            "use_planck": use_planck,
            "bounds_error": bounds_error,
            "path": path,
            "model_name": model_name,
        }

        # Last computed SED and the inputs that produced it (see initialize).
        self._cached_key = None
        self._cached_wngrid = None
        self._cached_sed = None

    @property
    def logg(self):
        if self.logg_value is None:
            import astropy.units as u
            from astropy.constants import G

            mass = self._mass * u.kg
            radius = self._radius * u.m

            small_g = (G * mass) / (radius**2)

            small_g = small_g.to(u.cm / u.s**2)

            return math.log10(small_g.value)
        else:
            return self.logg_value

    @property
    def metallicity(self):
        return self._metallicity

    def initialize(self, wngrid: npt.NDArray[np.float64]) -> None:
        """Initializes the blackbody spectrum on the given wavenumber grid

        Parameters
        ----------
        wngrid: :obj:`array`
            Wavenumber grid cm-1 to compute black body spectrum

        """
        # A retrieval calls initialize() for every model evaluation, usually with
        # unchanged stellar parameters and grid: reuse the last SED instead of
        # reloading the spectrum. Only the small interpolated SED is kept, not the
        # native spectrum, to avoid holding ~20 MB per MPI rank.
        key = (self.temperature, self.logg, self.metallicity, self.alpha, dict(self.get_spectrum_params))
        if key == self._cached_key and np.array_equal(wngrid, self._cached_wngrid):
            self.sed = self._cached_sed.copy()
            return

        if self.metallicity <= 0:
            msg = f"metallicity is in solar units (1.0 = solar) and must be positive, got {self.metallicity}"
            raise ValueError(msg)

        wlgrid, sed = get_spectrum(
            teff=self.temperature,
            logg=self.logg,
            feh=math.log10(self.metallicity),
            alpha=self.alpha,
            **self.get_spectrum_params,
        )

        native_wlgrid = 10000 / wngrid[::-1]

        current_wngrid = wlgrid.to(u.um).value

        sort_wngrid_indices = np.argsort(current_wngrid)
        current_wngrid = current_wngrid[sort_wngrid_indices]
        sed = sed[sort_wngrid_indices]

        sed_taurex = sed.to(u.W / u.m**2 / u.um)

        sed_interp = np.interp(native_wlgrid, current_wngrid, sed_taurex.value, left=0.0, right=0.0)

        self.sed = sed_interp[::-1]

        self._cached_key = key
        self._cached_wngrid = np.array(wngrid, copy=True)
        self._cached_sed = self.sed.copy()

    @classmethod
    def input_keywords(self) -> tuple[str, ...]:
        return ("phoenix4all",)
