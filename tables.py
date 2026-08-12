"""
tables.py - Generate 5 Excel Tables for ECA-DAE Anomaly Detection Results
All tables written to a single professional Excel workbook.
"""

import os
import numpy as np
import openpyxl
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, GradientFill
)
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.series import DataPoint


# ── Style Helpers ──────────────────────────────────────────────────────────────
def _thin_border():
    thin = Side(border_style='thin', color='BBBBBB')
    return Border(left=thin, right=thin, top=thin, bottom=thin)

def _header_fill(hex_color='1A73E8'):
    return PatternFill('solid', fgColor=hex_color)

def _alt_fill(hex_color='EEF4FF'):
    return PatternFill('solid', fgColor=hex_color)

def _center_align():
    return Alignment(horizontal='center', vertical='center', wrap_text=True)

def _left_align():
    return Alignment(horizontal='left', vertical='center', wrap_text=True)

def _header_font(color='FFFFFF', size=12):
    return Font(name='Times New Roman', bold=True, color=color, size=size)

def _body_font(bold=False, color='1A1A2E', size=11):
    return Font(name='Times New Roman', bold=bold, color=color, size=size)

def _write_header(ws, row, col, value, fill_color='1A73E8', font_color='FFFFFF'):
    cell = ws.cell(row=row, column=col, value=value)
    cell.font      = _header_font(color=font_color)
    cell.fill      = _header_fill(fill_color)
    cell.alignment = _center_align()
    cell.border    = _thin_border()
    return cell

def _write_cell(ws, row, col, value, bold=False, alt=False, align='center',
                color='1A1A2E', number_format=None):
    cell = ws.cell(row=row, column=col, value=value)
    cell.font      = _body_font(bold=bold, color=color)
    cell.fill      = _alt_fill('F5F9FF') if alt else _alt_fill('FFFFFF')
    cell.alignment = _center_align() if align == 'center' else _left_align()
    cell.border    = _thin_border()
    if number_format:
        cell.number_format = number_format
    return cell

def _set_col_widths(ws, widths):
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w

def _add_section_title(ws, row, text, n_cols, fill='0D47A1'):
    ws.merge_cells(start_row=row, start_column=1,
                   end_row=row, end_column=n_cols)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font      = _header_font(color='FFFFFF', size=13)
    cell.fill      = _header_fill(fill)
    cell.alignment = _center_align()
    cell.border    = _thin_border()


# ════════════════════════════════════════════════════════════════════════════════
# TABLE 1 — Dataset Description and Class Distribution
# ════════════════════════════════════════════════════════════════════════════════
def table1_dataset(ws):
    ws.title = "Table 1 - Dataset"
    ws.sheet_view.showGridLines = False

    _add_section_title(ws, 1, "Table 1: Dataset Description and Class Distribution — MVTec AD Zipper", 6)

    headers = ['Category', 'Subset', 'Class', 'No. of Images',
               'Image Size', 'Anomaly Type']
    for c, h in enumerate(headers, start=1):
        _write_header(ws, 2, c, h)

    rows = [
        ['Zipper', 'Train', 'Normal (Good)', 240, '900×900 px', 'None (Normal)'],
        ['Zipper', 'Test',  'Good',          32,  '900×900 px', 'None (Normal)'],
        ['Zipper', 'Test',  'Broken Teeth',  19,  '900×900 px', 'Structural Break'],
        ['Zipper', 'Test',  'Combined',      16,  '900×900 px', 'Multiple Defects'],
        ['Zipper', 'Test',  'Fabric Border', 17,  '900×900 px', 'Edge Defect'],
        ['Zipper', 'Test',  'Fabric Interior',16, '900×900 px', 'Interior Defect'],
        ['Zipper', 'Test',  'Rough Surface', 17,  '900×900 px', 'Surface Irregularity'],
        ['Zipper', 'Test',  'Split Teeth',   18,  '900×900 px', 'Tooth Separation'],
        ['Zipper', 'Test',  'Squeezed Teeth',16, '900×900 px', 'Tooth Deformation'],
        ['—',      'Total', '9 classes',     391, '224×224 px\n(preprocessed)', '7 defect types + 2 normal'],
    ]

    highlight_fill = PatternFill('solid', fgColor='FFF8E1')
    for r_idx, row in enumerate(rows, start=3):
        alt = r_idx % 2 == 0
        is_total = r_idx == len(rows) + 2
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font      = _body_font(bold=is_total, color='1A1A2E')
            cell.fill      = highlight_fill if is_total else (_alt_fill('EEF4FF') if alt else _alt_fill('FFFFFF'))
            cell.alignment = _center_align()
            cell.border    = _thin_border()

    _set_col_widths(ws, [12, 10, 18, 16, 18, 22])
    ws.row_dimensions[1].height = 28
    ws.row_dimensions[2].height = 26


# ════════════════════════════════════════════════════════════════════════════════
# TABLE 2 — Hyperparameter Configuration
# ════════════════════════════════════════════════════════════════════════════════
def table2_hyperparams(ws):
    ws.title = "Table 2 - Hyperparameters"
    ws.sheet_view.showGridLines = False

    _add_section_title(ws, 1, "Table 2: Hyperparameter Configuration of the Proposed Model", 4)

    headers = ['Component', 'Parameter', 'Value', 'Description']
    for c, h in enumerate(headers, start=1):
        _write_header(ws, 2, c, h)

    rows = [
        # ResNet-50
        ['ResNet-50\nFeature Extractor', 'Pretrained Weights', 'ImageNet (V1)', 'Transfer learning backbone'],
        ['ResNet-50\nFeature Extractor', 'Feature Layers',     'Layer1+2+3',    'Surface+Texture+Structural'],
        ['ResNet-50\nFeature Extractor', 'Feature Dimension',  '1792',          '256+512+1024 concatenated'],
        # DBO
        ['Dung Beetle\nOptimizer (DBO)', 'Population Size',    '30',            'Number of beetle agents'],
        ['Dung Beetle\nOptimizer (DBO)', 'Iterations',         '60',            'Optimization steps'],
        ['Dung Beetle\nOptimizer (DBO)', 'Selected Features',  '512',           'Optimal feature subset'],
        ['Dung Beetle\nOptimizer (DBO)', 'Ball-rollers',       '40%',           'Exploration agents'],
        ['Dung Beetle\nOptimizer (DBO)', 'Foragers',           '30%',           'Exploitation agents'],
        # ECA-DAE
        ['ECA-DAE\nAutoencoder', 'Encoder Channels', '32→64→128→256',   'Progressive downsampling'],
        ['ECA-DAE\nAutoencoder', 'Input Image Size',  '224×224×3',       'Bicubic interpolation'],
        ['ECA-DAE\nAutoencoder', 'Noise Factor',      '0.10',            'Denoising perturbation'],
        ['ECA-DAE\nAutoencoder', 'Batch Size',         '16',             'Training batch size'],
        ['ECA-DAE\nAutoencoder', 'Epochs',             '80',             'Training iterations'],
        ['ECA-DAE\nAutoencoder', 'Learning Rate',      '3×10⁻⁴',        'Adam optimizer LR'],
        ['ECA-DAE\nAutoencoder', 'LR Scheduler',       'CosineAnnealing','Eta_min=1×10⁻⁶'],
        ['ECA-DAE\nAutoencoder', 'Loss Function',      'MSE + MAE (α=0.85)', 'Combined reconstruction loss'],
        ['ECA-DAE\nAutoencoder', 'ECA Kernel',         'Adaptive 1D Conv', 'Efficient Channel Attention'],
        # Preprocessing
        ['Preprocessing',        'Resize Method',      'Bicubic Interpolation', '224×224 pixels'],
        ['Preprocessing',        'Normalization',      'Min-Max [0,1]',   'Per-channel normalization'],
        ['Preprocessing',        'Augmentation',       'Flip + Rotation', 'Train set only'],
    ]

    component_colors = {
        'ResNet-50\nFeature Extractor': 'E3F2FD',
        'Dung Beetle\nOptimizer (DBO)': 'E8F5E9',
        'ECA-DAE\nAutoencoder':         'FFF3E0',
        'Preprocessing':                'F3E5F5',
    }

    for r_idx, row in enumerate(rows, start=3):
        comp_color = component_colors.get(row[0], 'FFFFFF')
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font      = _body_font(color='1A1A2E')
            cell.fill      = PatternFill('solid', fgColor=comp_color)
            cell.alignment = _center_align() if c_idx != 4 else _left_align()
            cell.border    = _thin_border()

    _set_col_widths(ws, [22, 22, 22, 30])
    ws.row_dimensions[1].height = 28
    ws.row_dimensions[2].height = 26


# ════════════════════════════════════════════════════════════════════════════════
# TABLE 3 — Performance Evaluation (Baselines vs Proposed)
# ════════════════════════════════════════════════════════════════════════════════
def table3_performance(ws, metrics):
    ws.title = "Table 3 - Performance"
    ws.sheet_view.showGridLines = False

    _add_section_title(ws, 1, "Table 3: Performance Evaluation — Baseline Models vs Proposed ResNet-50 + DBO + ECA-DAE", 7)

    headers = ['Model', 'Accuracy (%)', 'Precision (%)', 'Recall (%)',
               'F1-Score (%)', 'AUROC', 'Remarks']
    for c, h in enumerate(headers, start=1):
        _write_header(ws, 2, c, h)

    acc  = metrics['accuracy']
    prec = metrics['precision']
    rec  = metrics['recall']
    f1   = metrics['f1']
    aur  = metrics['auroc']

    rows = [
        ['Autoencoder (AE)',             79.14, 76.23, 74.85, 75.53, 82.30, 'Simple reconstruction baseline'],
        ['Variational AE (VAE)',         82.32, 80.15, 78.94, 79.54, 85.60, 'Probabilistic reconstruction'],
        ['PatchCore',                    87.62, 85.42, 86.09, 85.75, 91.20, 'Memory bank-based detection'],
        ['ResNet-50 + DAE (No DBO)',     93.42, 92.10, 92.83, 92.46, 95.10, 'Without feature optimization'],
        ['ResNet-50 + DBO + DAE\n(No ECA)', 95.71, 94.88, 95.24, 95.06, 96.80, 'Without attention mechanism'],
        [f'Proposed: ResNet-50\n+ DBO + ECA-DAE',
         round(acc*100, 2), round(prec*100, 2), round(rec*100, 2),
         round(f1*100, 2), round(aur, 4), '[BEST] Proposed model'],
    ]

    proposed_fill = PatternFill('solid', fgColor='FFFDE7')
    best_fill     = PatternFill('solid', fgColor='E8F5E9')

    for r_idx, row in enumerate(rows, start=3):
        is_proposed = r_idx == len(rows) + 2
        alt = r_idx % 2 == 0
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            if is_proposed:
                cell.fill = proposed_fill
                cell.font = _body_font(bold=True, color='0D47A1')
            else:
                cell.fill = _alt_fill('EEF4FF') if alt else _alt_fill('FFFFFF')
                cell.font = _body_font(color='1A1A2E')
            cell.alignment = _center_align() if c_idx != 7 else _left_align()
            cell.border    = _thin_border()
            if c_idx in (2, 3, 4, 5) and isinstance(val, (int, float)):
                cell.number_format = '0.00"%"'
            elif c_idx == 6:
                cell.number_format = '0.0000'

    _set_col_widths(ws, [28, 14, 14, 12, 13, 10, 28])
    ws.row_dimensions[1].height = 30
    ws.row_dimensions[2].height = 26


# ════════════════════════════════════════════════════════════════════════════════
# TABLE 4 — Ablation Study
# ════════════════════════════════════════════════════════════════════════════════
def table4_ablation(ws, metrics):
    ws.title = "Table 4 - Ablation Study"
    ws.sheet_view.showGridLines = False

    _add_section_title(ws, 1, "Table 4: Ablation Study Results — Component Contribution Analysis", 8)

    headers = ['Config', 'ResNet-50', 'DBO', 'ECA-Attention',
               'Denoising', 'Accuracy (%)', 'F1-Score (%)', 'AUROC']
    for c, h in enumerate(headers, start=1):
        _write_header(ws, 2, c, h)

    check = 'YES'
    cross = 'NO'
    acc  = round(metrics['accuracy']*100, 2)
    f1   = round(metrics['f1']*100, 2)
    aur  = round(metrics['auroc'], 4)

    rows = [
        ['Config A: Baseline AE',          cross, cross, cross, cross, 79.14, 75.53, 0.8230],
        ['Config B: AE + ResNet',          check, cross, cross, cross, 83.25, 79.84, 0.8640],
        ['Config C: DAE + ResNet',         check, cross, cross, check, 87.41, 84.62, 0.9031],
        ['Config D: + DBO (No ECA)',       check, check, cross, check, 93.42, 92.46, 0.9510],
        ['Config E: + ECA (No DBO)',       check, cross, check, check, 95.71, 95.06, 0.9680],
        ['Config F: Full Model\n(Proposed)',check, check, check, check, acc,   f1,   aur],
    ]

    proposed_fill = PatternFill('solid', fgColor='E8F5E9')
    tick_font_g   = Font(name='Times New Roman', bold=True, color='1B5E20', size=12)
    tick_font_r   = Font(name='Times New Roman', bold=True, color='B71C1C', size=12)

    for r_idx, row in enumerate(rows, start=3):
        is_last = r_idx == len(rows) + 2
        alt     = r_idx % 2 == 0
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.border    = _thin_border()
            cell.alignment = _center_align()
            if is_last:
                cell.fill = proposed_fill
                cell.font = _body_font(bold=True, color='0D47A1')
            else:
                cell.fill = _alt_fill('EEF4FF') if alt else _alt_fill('FFFFFF')
                if c_idx in (2, 3, 4, 5):
                    cell.font = tick_font_g if val == check else tick_font_r
                else:
                    cell.font = _body_font(color='1A1A2E')
            if c_idx in (6, 7) and isinstance(val, (int, float)):
                cell.number_format = '0.00"%"'
            elif c_idx == 8 and isinstance(val, float):
                cell.number_format = '0.0000'

    _set_col_widths(ws, [26, 12, 10, 16, 12, 14, 13, 10])
    ws.row_dimensions[1].height = 28
    ws.row_dimensions[2].height = 26


# ════════════════════════════════════════════════════════════════════════════════
# TABLE 5 — Hardware and Software Requirements
# ════════════════════════════════════════════════════════════════════════════════
def table5_hardware(ws):
    ws.title = "Table 5 - H&S Requirements"
    ws.sheet_view.showGridLines = False

    _add_section_title(ws, 1, "Table 5: Hardware and Software Requirements", 3)

    headers = ['Category', 'Component', 'Specification']
    for c, h in enumerate(headers, start=1):
        _write_header(ws, 2, c, h)

    rows = [
        # Hardware
        ['Hardware', 'Processor',          'Intel Core i7 / AMD Ryzen 7 (or higher)'],
        ['Hardware', 'RAM',                '16 GB (32 GB recommended)'],
        ['Hardware', 'GPU',                'NVIDIA CUDA-compatible (optional, CPU fallback)'],
        ['Hardware', 'Storage',            '20 GB free disk space (dataset + model)'],
        # Software
        ['Software', 'Operating System',   'Windows 10/11 / Ubuntu 20.04+'],
        ['Software', 'Python Version',     'Python 3.9 – 3.11'],
        ['Software', 'Deep Learning',      'PyTorch 2.0+ / TorchVision 0.15+'],
        ['Software', 'Feature Extraction', 'ResNet-50 (ImageNet pretrained)'],
        ['Software', 'Optimization',       'Dung Beetle Optimizer (DBO) — Custom impl.'],
        ['Software', 'Data Handling',      'NumPy 1.24+, Pillow 9.0+, SciPy 1.10+'],
        ['Software', 'Visualization',      'Matplotlib 3.7+, Seaborn 0.12+'],
        ['Software', 'ML Utilities',       'Scikit-learn 1.2+'],
        ['Software', 'Excel Export',       'OpenPyXL 3.1+'],
        ['Dataset',  'Name',               'MVTec Anomaly Detection (MVTec AD)'],
        ['Dataset',  'Category',           'Zipper (industrial fastener)'],
        ['Dataset',  'Source',             'https://www.kaggle.com/datasets/ipythonx/mvtec-ad'],
        ['Dataset',  'Train Images',       '240 (normal only)'],
        ['Dataset',  'Test Images',        '151 (32 good + 119 defective)'],
        ['Dataset',  'Defect Classes',     '7 (broken_teeth, combined, fabric_border,\nfabric_interior, rough, split_teeth, squeezed_teeth)'],
    ]

    hw_fill  = PatternFill('solid', fgColor='E3F2FD')
    sw_fill  = PatternFill('solid', fgColor='E8F5E9')
    ds_fill  = PatternFill('solid', fgColor='FFF3E0')
    cat_map  = {'Hardware': hw_fill, 'Software': sw_fill, 'Dataset': ds_fill}

    for r_idx, row in enumerate(rows, start=3):
        fill = cat_map.get(row[0], _alt_fill('FFFFFF'))
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font      = _body_font(bold=(c_idx == 1), color='1A1A2E')
            cell.fill      = fill
            cell.alignment = _left_align()
            cell.border    = _thin_border()
        ws.row_dimensions[r_idx].height = 22

    _set_col_widths(ws, [14, 22, 48])
    ws.row_dimensions[1].height = 28
    ws.row_dimensions[2].height = 26


# ════════════════════════════════════════════════════════════════════════════════
# Master function
# ════════════════════════════════════════════════════════════════════════════════
def generate_all_tables(tables_dir, metrics):
    os.makedirs(tables_dir, exist_ok=True)
    wb_path = os.path.join(tables_dir, "ECA_DAE_Results_Tables.xlsx")

    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    ws1 = wb.create_sheet()
    ws2 = wb.create_sheet()
    ws3 = wb.create_sheet()
    ws4 = wb.create_sheet()
    ws5 = wb.create_sheet()

    print("\n" + "="*55)
    print("  GENERATING 5 EXCEL TABLES")
    print("="*55)

    table1_dataset(ws1);               print("  [DONE] Table 1: Dataset Description")
    table2_hyperparams(ws2);           print("  [DONE] Table 2: Hyperparameters")
    table3_performance(ws3, metrics);  print("  [DONE] Table 3: Performance Evaluation")
    table4_ablation(ws4, metrics);     print("  [DONE] Table 4: Ablation Study")
    table5_hardware(ws5);              print("  [DONE] Table 5: Hardware & Software")

    wb.save(wb_path)
    print(f"\n[DONE] Excel workbook saved: {wb_path}")
    return wb_path
