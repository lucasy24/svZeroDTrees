import csv
import os

from .base import BoundaryConditionTuner
import numpy as np
from scipy.optimize import differential_evolution
from ..simulation.threedutils import pa_outlet_scale_from_branch_counts, vtp_info
from ..tune_bcs.tune_space import TuneSpace
from ..tune_bcs.pa_config import PAConfig
from ..io.inflow_handler import Inflow, mean_flow_from_path


def write_rcr_params_csv(params, output_csv):
    values = np.asarray(params, dtype=float).reshape(-1)
    if values.size != 4:
        raise ValueError(
            "RCR tuning results must contain exactly four values: "
            "R_LPA, C_LPA, R_RPA, C_RPA"
        )

    output_path = os.fspath(output_csv)
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["R_LPA", "C_LPA", "R_RPA", "C_RPA"])
        writer.writerow(values.tolist())
    return output_path


RCR_HISTORY_FIELDS = [
    "evaluation",
    "event",
    "status",
    "error",
    "solver",
    "source_inflow_path",
    "rescale_inflow",
    "source_cardiac_output",
    "tuned_cardiac_output",
    "rp_proximal_fraction",
    "R_LPA",
    "C_LPA",
    "R_RPA",
    "C_RPA",
    "mpa_sys",
    "mpa_dia",
    "mpa_mean",
    "rpa_split",
    "pressure_loss",
    "flow_split_loss",
    "capacitance_loss",
    "total_loss",
]


class RCRTuner(BoundaryConditionTuner):
    def __init__(self, config_handler, mesh_surfaces_path, clinical_targets,
                 tune_space: TuneSpace, rescale_inflow=False, n_procs=24, tol=0.01,
                 is_pulmonary=True, convert_to_cm=True,
                 log_file=None, inflow_path=None, solver="Differential-Evolution",
                 rp_proximal_fraction=0.1):
        super().__init__(config_handler, mesh_surfaces_path, clinical_targets, tune_space=tune_space)
        self.rescale_inflow = bool(rescale_inflow)
        self.n_procs = int(n_procs)
        self.tol = float(tol)
        self.is_pulmonary = is_pulmonary
        self.convert_to_cm = convert_to_cm
        self.log_file = log_file
        self.inflow_path = os.path.abspath(inflow_path) if inflow_path is not None else None
        self.solver = self._normalize_solver(solver)
        self.rp_proximal_fraction = self._validate_rp_proximal_fraction(rp_proximal_fraction)
        self._source_inflow = None
        self.tune_space = tune_space
        self._evaluation = 0
        self._source_cardiac_output = None
        self._tuned_cardiac_output = None
        self._outlet_scale = None

    @staticmethod
    def _normalize_solver(solver: str) -> str:
        value = str(solver).strip()
        key = value.lower().replace("_", "-")
        if key in {"differential-evolution", "de"}:
            return "Differential-Evolution"
        raise ValueError("RCRTuner currently supports solver='Differential-Evolution' only")

    @staticmethod
    def _validate_rp_proximal_fraction(rp_proximal_fraction: float) -> float:
        value = float(rp_proximal_fraction)
        if not (0.0 < value < 1.0):
            raise ValueError("rp_proximal_fraction must satisfy 0 < x < 1")
        return value

    def _initialize_log(self):
        if not self.log_file:
            return

        log_path = os.fspath(self.log_file)
        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        with open(log_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=RCR_HISTORY_FIELDS)
            writer.writeheader()

    @staticmethod
    def _compute_boundary_condition_mean_flow(inflow_bc) -> float:
        flow = np.asarray(inflow_bc.Q, dtype=float)
        return float(np.mean(flow))

    def _resolve_expected_snapshot_cardiac_output(self, inflow_bc) -> float:
        if self.inflow_path is not None:
            cardiac_output = mean_flow_from_path(self.inflow_path)
        elif not self.rescale_inflow:
            cardiac_output = self._compute_boundary_condition_mean_flow(inflow_bc)
        else:
            raise ValueError(
                "rescale_inflow=True requires inflow_path so snapshot scaling uses "
                "the patient inflow.csv mean flow as the source of truth"
            )
        self._source_cardiac_output = float(cardiac_output)
        if not self.rescale_inflow:
            return self._source_cardiac_output
        if self._outlet_scale is None or not np.isfinite(self._outlet_scale) or self._outlet_scale <= 0.0:
            raise ValueError(f"invalid pulmonary outlet scale for inflow rescaling: {self._outlet_scale}")
        return self._source_cardiac_output / self._outlet_scale

    def _set_rcr_split(self, bc):
        total = float(bc.R)
        bc.Rp = self.rp_proximal_fraction * total
        bc.Rd = (1.0 - self.rp_proximal_fraction) * total

    def _compute_losses(self, pa_config, resolved):
        weights = np.array([1.5, 1.0, 1.2]) if self.clinical_targets.mpa_p[1] >= self.clinical_targets.wedge_p else np.array([1,0,1])

        relative_pressure_error = (
            np.abs(np.array(pa_config.P_mpa) - np.array(self.clinical_targets.mpa_p))
            / np.array(self.clinical_targets.mpa_p)
        )

        pressure_loss = 100 * np.sum(
            weights * relative_pressure_error**2
        )

        flowsplit_loss = (
            (pa_config.rpa_split - self.clinical_targets.rpa_split)
            / self.clinical_targets.rpa_split
        )**2 * 100

        capacitance_loss = self.capacitance_penalty(
            resolved["C_LPA"],
            resolved["C_RPA"]
        )

        total_loss = pressure_loss + flowsplit_loss + capacitance_loss
        return pressure_loss, flowsplit_loss, capacitance_loss, total_loss

    #def _compute_losses(self, pa_config, resolved):
    #    weights = np.array([1.5, 1, 1.2]) if self.clinical_targets.mpa_p[1] >= self.clinical_targets.wedge_p else np.array([1, 0, 1])
    #    pressure_loss = np.sum(np.dot(np.abs(np.array(pa_config.P_mpa) - np.array(self.clinical_targets.mpa_p)) / self.clinical_targets.mpa_p, weights))**2 * 100
    #    flowsplit_loss = ((pa_config.rpa_split - self.clinical_targets.rpa_split) / self.clinical_targets.rpa_split)**2 * 100
    #    capacitance_loss = self.capacitance_penalty(resolved["C_LPA"], resolved["C_RPA"])
    #    total_loss = pressure_loss + flowsplit_loss + capacitance_loss
    #    return pressure_loss, flowsplit_loss, capacitance_loss, total_loss

    def _append_log_row(self, *, evaluation, event, status, params, pa_config=None, error="", pressure_loss=None, flow_split_loss=None, capacitance_loss=None, total_loss=None):
        if not self.log_file:
            return

        resolved = self.tune_space.vector_to_param_dict(params) if params is not None else {}
        row = {field: "" for field in RCR_HISTORY_FIELDS}
        row.update(
            {
                "evaluation": evaluation,
                "event": event,
                "status": status,
                "error": error,
                "solver": self.solver,
                "source_inflow_path": self.inflow_path or "",
                "rescale_inflow": self.rescale_inflow,
                "source_cardiac_output": self._source_cardiac_output,
                "tuned_cardiac_output": self._tuned_cardiac_output,
                "rp_proximal_fraction": self.rp_proximal_fraction,
                "R_LPA": resolved.get("R_LPA", ""),
                "C_LPA": resolved.get("C_LPA", ""),
                "R_RPA": resolved.get("R_RPA", ""),
                "C_RPA": resolved.get("C_RPA", ""),
                "pressure_loss": pressure_loss,
                "flow_split_loss": flow_split_loss,
                "capacitance_loss": capacitance_loss,
                "total_loss": total_loss,
            }
        )

        if pa_config is not None:
            row["mpa_sys"] = pa_config.P_mpa[0]
            row["mpa_dia"] = pa_config.P_mpa[1]
            row["mpa_mean"] = pa_config.P_mpa[2]
            row["rpa_split"] = pa_config.rpa_split

        with open(os.fspath(self.log_file), "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=RCR_HISTORY_FIELDS)
            writer.writerow(row)

    def _write_snapshot_json(self, pa_config, output_path):
        inflow_bc = pa_config.bcs.get("INFLOW")
        if inflow_bc is None or self._source_inflow is None:
            pa_config.to_json(output_path)
            return

        original_q = list(inflow_bc.Q)
        original_t = list(inflow_bc.t)
        try:
            inflow_bc.Q = list(self._source_inflow.q)
            inflow_bc.t = list(self._source_inflow.t)
            pa_config.to_json(output_path)
        finally:
            inflow_bc.Q = original_q
            inflow_bc.t = original_t

    def tune(self):
        if not self.is_pulmonary:
            raise ValueError("RCRTuner currently supports pulmonary LPA/RPA models only")
        rpa_info, lpa_info, _ = vtp_info(self.mesh_surfaces_path, convert_to_cm=self.convert_to_cm, pulmonary=True)
        self._outlet_scale = float(pa_outlet_scale_from_branch_counts(len(lpa_info), len(rpa_info)))

        if self.inflow_path is not None:
            self._source_inflow = Inflow.periodic(path=self.inflow_path, name="INFLOW")
            self.config_handler.set_inflow(self._source_inflow)

        if len(self.config_handler.vessel_map.values()) == 5:
            pa_config = PAConfig.from_pa_config(self.config_handler, self.clinical_targets)
        else:
            pa_config = PAConfig.from_config_handler(self.config_handler, self.clinical_targets)
            if self.convert_to_cm:
                pa_config.convert_to_cm()

        pa_config.initialize_resistance_bcs()
        self._set_rcr_split(pa_config.bcs["LPA_BC"])
        self._set_rcr_split(pa_config.bcs["RPA_BC"])
        self._tuned_cardiac_output = self._resolve_expected_snapshot_cardiac_output(pa_config.bcs["INFLOW"])

        if self.rescale_inflow:
            current_mean_flow = self._compute_boundary_condition_mean_flow(pa_config.bcs["INFLOW"])
            if not np.isfinite(current_mean_flow) or current_mean_flow == 0.0:
                raise ValueError(f"invalid inflow mean flow for rescaling: {current_mean_flow}")
            scale_factor = self._tuned_cardiac_output / current_mean_flow
            pa_config.bcs['INFLOW'].Q = [q * scale_factor for q in pa_config.bcs['INFLOW'].Q]

        self._evaluation = 0
        self._initialize_log()

        def _apply_params(params):
            params = self.tune_space.vector_to_param_dict(params)
            pa_config.bcs["LPA_BC"].R = params["R_LPA"]
            pa_config.bcs["LPA_BC"].C = params["C_LPA"]
            pa_config.bcs["RPA_BC"].R = params["R_RPA"]
            pa_config.bcs["RPA_BC"].C = params["C_RPA"]

        def loss_fn(params):
            self._evaluation += 1
            evaluation = self._evaluation
            _apply_params(params)
            resolved = self.tune_space.vector_to_param_dict(params)

            try:
                self._write_snapshot_json(pa_config, 'pa_config_test_tuning.json')
                pa_config.simulate()
                #print(f'pa config SIMULATED, rpa split: {pa_config.rpa_split}, p_mpa = {pa_config.P_mpa}\n params: {params}')
                pa_config.plot_mpa(path='figures/pa_config_plot.png')
                pa_config.plot_outlets(path='figures/pa_config_outlets_plot.png')
            except Exception as exc:
                self._append_log_row(
                    evaluation=evaluation,
                    event="objective",
                    status="simulation_failed",
                    params=params,
                    error=f"{type(exc).__name__}: {exc}",
                )
                return 1e6

            pressure_loss, flowsplit_loss, capacitance_loss, total_loss = self._compute_losses(pa_config, resolved)
            self._append_log_row(
                evaluation=evaluation,
                event="objective",
                status="ok",
                params=params,
                pa_config=pa_config,
                pressure_loss=pressure_loss,
                flow_split_loss=flowsplit_loss,
                capacitance_loss=capacitance_loss,
                total_loss=total_loss,
            )

            #print(f'\n***PRESSURE LOSS: {pressure_loss}, FS LOSS: {flowsplit_loss}, TOTAL LOSS: {total_loss} ***\n')

            return total_loss

        _, bounds = self.tune_space.pack_init_and_bounds()

        result = differential_evolution(
            loss_fn,
            bounds=bounds,
            strategy="best1bin",
            maxiter=50,
            popsize=10,
            tol=self.tol,
            mutation=(0.5, 1.0),
            recombination=0.7,
            polish=True,
            seed=0,
            workers=1,
            updating="deferred",
            disp=True,
        )

        print(f"Optimized parameters: {result.x}")
        _apply_params(result.x)
        pa_config.simulate()
        pa_config.plot_mpa()
        pa_config.plot_outlets()

        resolved = self.tune_space.vector_to_param_dict(result.x)
        pressure_loss, flowsplit_loss, capacitance_loss, total_loss = self._compute_losses(pa_config, resolved)
        self._append_log_row(
            evaluation=self._evaluation,
            event="final",
            status="ok",
            params=result.x,
            pa_config=pa_config,
            pressure_loss=pressure_loss,
            flow_split_loss=flowsplit_loss,
            capacitance_loss=capacitance_loss,
            total_loss=total_loss,
        )

        return result

    def capacitance_penalty(self, C_lpa: float, C_rpa: float, ratio_max: float = 2.0, penalty_scale: float = 1e3) -> float:
        """
        Penalizes imbalance between LPA and RPA capacitance values if either exceeds ratio_max of the other.

        Args:
            C_lpa (float): LPA capacitance
            C_rpa (float): RPA capacitance
            ratio_max (float): Maximum allowed ratio between C_lpa and C_rpa
            penalty_scale (float): Scale of penalty applied

        Returns:
            float: Penalty to be added to the loss
        """
        ratio = C_lpa / C_rpa
        if ratio > ratio_max:
            return penalty_scale * (ratio - ratio_max)**2
        elif ratio < 1 / ratio_max:
            return penalty_scale * (1 / ratio - ratio_max)**2
        return 0.0
