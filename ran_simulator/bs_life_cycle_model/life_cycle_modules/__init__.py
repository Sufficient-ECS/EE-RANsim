"""Foreground process quantities of the base station life-cycle modules."""

from .bbu_production_model import (BBU_PROCESSES, bbu_elec_quantities, bbu_mech_quantities,
                                   bbu_tran_quantities, bbu_asse_quantities, bbu_production_quantities)
from .ru_production_model import (RU_PROCESSES, ru_elec_quantities, ru_mech_quantities,
                                  ru_tran_quantities, ru_asse_quantities, ru_production_quantities)
from .au_production_model import (AU_PROCESSES, antenna_elements, antenna_area, au_elec_quantities,
                                  au_mech_quantities, au_tran_quantities, au_asse_quantities,
                                  au_production_quantities)
from .cab_production_model import CAB_PROCESSES, cab_elec_quantities, cab_production_quantities
from .psu_production_model import (PSU_PROCESSES, psu_elec_quantities, psu_mech_quantities,
                                   psu_tran_quantities, psu_asse_quantities, psu_production_quantities)
from .distribution_model import (DIST_PROCESSES, dist_pack_quantities, dist_tran_quantities,
                                 dist_inst_quantities, distribution_quantities)
from .use_model import USE_PROCESSES, use_quantities
from .end_of_life_model import (EOL_PROCESSES, eol_asse_quantities, eol_tran_quantities,
                                eol_waste_quantities, end_of_life_quantities)

__all__ = [
    "BBU_PROCESSES", "bbu_elec_quantities", "bbu_mech_quantities",
    "bbu_tran_quantities", "bbu_asse_quantities", "bbu_production_quantities",
    "RU_PROCESSES", "ru_elec_quantities", "ru_mech_quantities",
    "ru_tran_quantities", "ru_asse_quantities", "ru_production_quantities",
    "AU_PROCESSES", "antenna_elements", "antenna_area", "au_elec_quantities",
    "au_mech_quantities", "au_tran_quantities", "au_asse_quantities",
    "au_production_quantities",
    "CAB_PROCESSES", "cab_elec_quantities", "cab_production_quantities",
    "PSU_PROCESSES", "psu_elec_quantities", "psu_mech_quantities",
    "psu_tran_quantities", "psu_asse_quantities", "psu_production_quantities",
    "DIST_PROCESSES", "dist_pack_quantities", "dist_tran_quantities",
    "dist_inst_quantities", "distribution_quantities",
    "USE_PROCESSES", "use_quantities",
    "EOL_PROCESSES", "eol_asse_quantities", "eol_tran_quantities",
    "eol_waste_quantities", "end_of_life_quantities",
]
