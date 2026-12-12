package com.linnan.blindassist

import android.os.SystemClock
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** Layout only: no TTS, socket connection, recording or changes to device settings. */
@RunWith(AndroidJUnit4::class)
class AlertTrialPanelTest {
    @get:Rule val compose = createComposeRule()

    @Test fun comparisonIsOptInAndBothMarksAreReachableAtDoubleFontSize() {
        val scene = mutableStateOf<TrialScene?>(null)
        val trial = mutableStateOf<AlertTrial?>(null)
        compose.setContent {
            CompositionLocalProvider(LocalDensity provides Density(LocalDensity.current.density, 2f)) {
                MaterialTheme {
                    Column(Modifier.width(300.dp).verticalScroll(rememberScrollState())) {
                        TrialPanel(trial.value != null, scene.value, trial.value, "", false, false,
                            { scene.value = it }, {})
                    }
                }
            }
        }
        compose.onNodeWithTag("trial_enable").assertIsOff().performClick()
        TrialScene.entries.forEach {
            compose.onNodeWithText(it.label).performScrollTo().assertIsDisplayed().assertHasClickAction()
        }
        compose.onNodeWithText("正对玻璃门").performScrollTo().performClick().assertIsSelected()
        compose.runOnIdle {
            assertEquals(TrialScene.DOOR, scene.value)
            trial.value = AlertTrial(TrialScene.DOOR, SystemClock.elapsedRealtime(), false, true)
        }
        compose.onNodeWithText("标记起点").performScrollTo().performClick()
        compose.onNodeWithText("到达参考线").performScrollTo().performClick()
        compose.onNodeWithTag("trial_mark").assertDoesNotExist()
    }
}
