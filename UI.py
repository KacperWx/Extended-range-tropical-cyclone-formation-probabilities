import sys
from datetime import datetime, timedelta
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QStackedWidget, QMessageBox,
    QFrame, QSizePolicy
)
from PyQt5.QtCore import Qt, QSize, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QPalette, QColor, QIcon
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import cartopy.feature as cfeature
import cartopy.crs as ccrs
import numpy as np

import forecasthandling as fh
import probabilityprediction as pp

class MatplotlibCanvas(FigureCanvas):

    def __init__(self, parent=None, width=12, height=12, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super(MatplotlibCanvas, self).__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.updateGeometry()

class LoadingPopup(QMessageBox):

    def __init__(self, message="Loading, please wait..."):
        super().__init__()

        # window properties
        self.setWindowTitle("Loading")
        self.setText(message)
        self.setIcon(QMessageBox.Information)

        # removes buttons, prevents closing of loading message for example
        self.setStandardButtons(QMessageBox.NoButton)

        # Makes it stay on top and modal
        self.setWindowModality(Qt.ApplicationModal)

        # prevent closing with X button
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)

    def show_loading(self):
        self.show()
        QApplication.processEvents()  # Force UI update

    def close_loading(self):
        self.close()

class WelcomeScreen(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(30)

        # Title
        title = QLabel("Extended-range Tropical Cyclone Prediction")
        title.setAlignment(Qt.AlignCenter)
        title_font = QFont("Arial", 25)
        title.setFont(title_font)
        title.setStyleSheet("color: #2c3e50; margin: 20px;")

        # Subtitle
        subtitle = QLabel("Using a convolutional neutral network")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle_font = QFont("Arial", 14)
        subtitle.setFont(subtitle_font)
        subtitle.setStyleSheet("color: #7f8c8d; margin-bottom: 40px;")

        # Button container
        button_container = QWidget()
        button_layout = QVBoxLayout()
        button_layout.setSpacing(20)

        # Real-time forecast button
        self.realtime_btn = QPushButton("Real-Time Forecast")
        self.realtime_btn.setMinimumSize(200, 70)
        self.realtime_btn.setFont(QFont("Arial", 14, QFont.Bold))
        self.realtime_btn.setStyleSheet("""
            QPushButton {
                background-color: green;
                color: white;
                border: none;
                border-radius: 10px;
                padding: 15px;
            }
            QPushButton:hover {
                background-color: darkgreen;
            }
            QPushButton:pressed {
                background-color: #21618c;
            }
        """)

        # # Past forecasts button
        # self.past_btn = QPushButton("Past Forecasts")
        # self.past_btn.setMinimumSize(300, 70)
        # self.past_btn.setFont(QFont("Arial", 14, QFont.Bold))
        # self.past_btn.setStyleSheet("""
        #     QPushButton {
        #         background-color: #2ecc71;
        #         color: white;
        #         border: none;
        #         border-radius: 10px;
        #         padding: 15px;
        #     }
        #     QPushButton:hover {
        #         background-color: #27ae60;
        #     }
        #     QPushButton:pressed {
        #         background-color: #1e8449;
        #     }
        # """)

        button_layout.addWidget(self.realtime_btn)
        # button_layout.addWidget(self.past_btn)
        button_container.setLayout(button_layout)

        # Footer
        footer = QLabel("Computer Science Non-Examined Assessment")
        footer.setAlignment(Qt.AlignCenter)
        footer.setFont(QFont("Arial", 10))
        footer.setStyleSheet("color: #95a5a6; margin-top: 50px;")

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(button_container, alignment=Qt.AlignCenter)
        layout.addStretch()
        layout.addWidget(footer)

        self.setLayout(layout)

class ForecastWorker(QThread): # Memory heaving processes run separate from the GUI to keep it from crashing
    finished = pyqtSignal(object, object, object, object, object, object)  # Signal to emit data for plotting
    error = pyqtSignal(str)  # Emits error message

    def __init__(self, init_time):
        super().__init__()
        self.init_time = init_time

    def run(self):
        try:
            # runs in separate thread, won't freeze GUI, tries to get forecast data
            X, lat_array, lon_array, init_time = fh.download_forecast_data(self.init_time)
        except Exception as e:
            print(e)
            self.error.emit(str(e))
            return

        try:
            # runs in separate thread, won't freeze GUI, tries to make prediction, and then emits for plotting
            X, y_pred, times, processed, lat_array_ds, lon_array_ds = pp.prediction_init(X, self.init_time, lat_array, lon_array)
            self.finished.emit(X, y_pred, times, processed, lat_array_ds, lon_array_ds) # Emits signal as described above
        except Exception as e:
            print(e)
            self.error.emit(str(e))
            return

class RealtimeForecastScreen(QWidget): # this screen appears when button from home screen is clicked to view probabilitistics forecasts

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setSpacing(20)

        # Header
        header_layout = QHBoxLayout()

        self.back_btn = QPushButton("← Back")
        self.back_btn.setFont(QFont("Arial", 11))
        self.back_btn.setMaximumWidth(100)
        self.back_btn.setStyleSheet("""
            QPushButton {
                background-color: grey;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px 15px;
            }
            QPushButton:hover {
                background-color: darkgrey;
            }
        """)

        time = datetime.utcnow() # current time
        timew1 = time + timedelta(weeks=1) # time in 1 weeks
        timew2 = time + timedelta(weeks=2) # time in 2 weeks
        timew1 = f'{timew1.year}/{timew1.month}/{timew1.day}' # current time full string
        timew2 = f'{timew2.year}/{timew2.month}/{timew2.day}' # week 2 time full string

        header_title = QLabel(f"Real-Time Probabilistic Forecast for Week 2\n({timew1} - {timew2})") # period for which the forecast is valid for
        header_title.setFont(QFont("Arial", 20, QFont.Bold))
        header_title.setStyleSheet("color: #2c3e50;")

        header_layout.addWidget(self.back_btn)
        header_layout.addStretch()
        header_layout.addWidget(header_title)
        header_layout.addStretch()

        # Spacer for symmetry
        spacer_label = QLabel("")
        spacer_label.setMaximumWidth(100)
        header_layout.addWidget(spacer_label)

        # Info panel to show user the current time
        info_panel = QFrame()
        info_panel.setStyleSheet("""
            QFrame {
                background-color: #ecf0f1;
                border-radius: 8px;
                padding: 15px;
            }
        """)
        info_layout = QVBoxLayout()

        current_time = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        info_label = QLabel(f"Current Time: {current_time}")
        info_label.setFont(QFont("Arial", 11))
        info_label.setStyleSheet("color: #34495e;")

        info_layout.addWidget(info_label)
        info_panel.setLayout(info_layout)

        # Generate button
        self.generate_btn = QPushButton("Generate latest")
        self.generate_btn.setMinimumSize(150, 70)
        self.generate_btn.setFont(QFont("Arial", 13, QFont.Bold))
        self.generate_btn.setStyleSheet("""
            QPushButton {
                background-color: green;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px;
            }
            QPushButton:hover {
                background-color: darkgreen;
            }
            QPushButton:pressed {
                background-color: darkgrey;
            }
        """)
        self.generate_btn.clicked.connect(self.generate_realtime_plot) # When generate button clicked, signal sent to 'forecastworker'

        # Plot container
        self.plot_container = QWidget()
        self.plot_layout = QVBoxLayout()
        self.plot_container.setLayout(self.plot_layout)

        layout.addLayout(header_layout)
        layout.addWidget(info_panel)
        layout.addWidget(self.generate_btn)
        layout.addWidget(self.plot_container)
        layout.addStretch()

        self.setLayout(layout)


    def get_latest_forecast_time(self):
        try:
            current_time = datetime.utcnow() # Get current UTC time

            adjusted_time = current_time - timedelta(hours=12) # Subtracting 12 hours for mcurrent to ensure data availability

            # Rounds to nearest 00 or 12 UTC
            if adjusted_time.hour < 12:
                # Uses 00 UTC
                forecast_time = adjusted_time.replace(hour=0, minute=0, second=0, microsecond=0)
            else:
                # Uses 12 UTC
                forecast_time = adjusted_time.replace(hour=12, minute=0, second=0, microsecond=0)

            return True, forecast_time

        except Exception as e:
            return False, f"Error determining forecast time: {str(e)}"

    def generate_realtime_plot(self):
        # Validate input
        valid, init_time = self.get_latest_forecast_time()

        if not valid:
            QMessageBox.warning(self, "Invalid Input", init_time)
            return

        # Clear previous plot if exists
        if self.canvas:
            self.plot_layout.removeWidget(self.canvas)
            self.canvas.deleteLater()

        # Create new canvas
        self.canvas = MatplotlibCanvas(self, width=10, height=7)

        # Show loading popup
        self.loading_popup = LoadingPopup("Processing forecast data, please wait...")
        self.loading_popup.show()
        QApplication.processEvents()

        # Start worker thread for heavy processing
        self.worker = ForecastWorker(init_time)
        self.worker.finished.connect(self.on_forecast_ready)
        self.worker.error.connect(self.on_forecast_error)
        self.worker.start()

    def on_forecast_ready(self, X_forecast, y_pred, times, processed, lat_array_ds, lon_array_ds, timestep_index=0): # called if probabilities successfully retrieved
        # Close loading popup
        if self.loading_popup:
            self.loading_popup.close()
            self.loading_popup = None

        # Clear previous plot if exists
        if self.canvas:
            self.plot_layout.removeWidget(self.canvas)
            self.canvas.deleteLater()

        # Create new canvas
        self.canvas = MatplotlibCanvas(self, width=10, height=7)

        # Create plot
        self.canvas.fig.clear()
        ax = self.canvas.fig.add_subplot(111,projection=ccrs.PlateCarree(central_longitude=180))

        print(f"Lon array: {lon_array_ds}")

        lon_array_ds = lon_array_ds - 180 # ensuring data is plotted on the map correctly along correct axis
        print(f"Lon array: {lon_array_ds}")

        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=3)
        ax.add_feature(cfeature.LAND, color='lightgrey', zorder=3)
        ax.add_feature(cfeature.OCEAN, color='lightblue', zorder=1)

        ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)

        # Define extent
        extent = [lon_array_ds.min(), lon_array_ds.max(),
                  -40, 40] # not too big, enough to show the tropics (where we are interested)

        # Processed probability
        im = ax.pcolormesh(
            lon_array_ds, lat_array_ds,
            processed[timestep_index],
            cmap='hot_r',
            vmin=0, vmax=1,
            zorder=2,
            transform=ccrs.PlateCarree())

        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')

        ax.set_title(f"Week 2 Probabilistic TC formation forecast | Initial time: {times}")

        ax.set_extent(extent, crs=ccrs.PlateCarree())
        for spine in ax.spines.values():
            spine.set_visible(False)

        cbar = self.canvas.fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, shrink=0.8)
        cbar.set_label('Genesis Probability', fontsize=10)

        self.canvas.fig.tight_layout()

        self.plot_layout.addWidget(self.canvas)

        self.canvas.draw()

    def on_forecast_error(self, error_msg): #Show message box is probabilities not retrieved successfully
        if self.loading_popup:
            self.loading_popup.close()
            self.loading_popup = None

        QMessageBox.critical(self, "Error", f"Failed to process forecast:\n{error_msg}")

class CycloneForecastApp(QMainWindow): # main menu,

    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        # Window setup
        self.setWindowTitle("Tropical Cyclone Probabilitic Forecasts")
        self.setGeometry(100, 100, 1200, 800)
        self.setMinimumSize(1000, 700)

        # Set window style
        self.setStyleSheet("""
            QMainWindow {
                background-color: #ffffff;
            }
        """)

        # central widget with stacked layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)

        # stacked widget for screen management
        self.stacked_widget = QStackedWidget()

        # screens when called
        self.welcome_screen = WelcomeScreen()
        self.realtime_screen = RealtimeForecastScreen()
        # self.past_screen = PastForecastsScreen()

        # screens to stacked widget when called
        self.stacked_widget.addWidget(self.welcome_screen)
        self.stacked_widget.addWidget(self.realtime_screen)
        # self.stacked_widget.addWidget(self.past_screen)

        # navigation signals
        self.welcome_screen.realtime_btn.clicked.connect(lambda: self.stacked_widget.setCurrentIndex(1)) # button sends user to probability forecast
        self.realtime_screen.back_btn.clicked.connect(lambda: self.stacked_widget.setCurrentIndex(0)) # button sends user back to home screen

        main_layout.addWidget(self.stacked_widget) # widget structure added to overall layout

        self.stacked_widget.setCurrentIndex(0) # Show welcome screen by default


def main(loadingcheck): # Function that shows a loading message with details while background processes take place, when model is training
    app = QApplication(sys.argv)

    app.setFont(QFont("Arial", 10))

    if loadingcheck==True: # message appears when model training
        loading = LoadingPopup("Loading application, please wait...")
        loading.show_loading()

    elif loadingcheck==False: # model training finished, closes message and opens the app window
        loading = LoadingPopup("Loading application, please wait...")
        loading.close_loading()

        # Create and show main window
        window = CycloneForecastApp() #
        window.show()

        sys.exit(app.exec_()) # ends programs upon exiting window

# if __name__ == "__main__":
#      main()
